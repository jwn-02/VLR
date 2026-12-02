"""Cache positions describe inputs, not the next token predicted by a query."""

from dataclasses import dataclass, asdict
import torch


@dataclass(frozen=True)
class StepContext:
    step: int
    phase: str
    query_positions: tuple[int, ...]
    input_token_ids: tuple[int, ...]
    input_kind: str
    visual_positions: tuple[int, ...]
    previous_latent_positions: tuple[int, ...]
    latent_segment: int | None

    def metadata(self):
        return asdict(self)

    def targets(self):
        if self.phase == "latent":
            return {"LV": self.visual_positions,
                    "LL_previous": self.previous_latent_positions,
                    "LL_self": self.query_positions}
        if self.phase == "text":
            return {"TL": self.previous_latent_positions, "TV": self.visual_positions}
        return {}


class PositionTracker:
    """One complete, non-chunked prefill followed by contiguous cached steps."""

    def __init__(self, prompt_ids, image_token_id, attention_mask=None):
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[1] == 0:
            raise ValueError("Expected nonempty processor input_ids with batch size 1")
        self.prompt_ids = prompt_ids.detach().cpu().clone()
        valid = torch.ones_like(self.prompt_ids, dtype=torch.bool)
        if attention_mask is not None:
            if attention_mask.shape != prompt_ids.shape:
                raise ValueError("Prompt attention_mask shape mismatch")
            valid = attention_mask.detach().cpu().bool()
        self.visual = tuple(torch.where((self.prompt_ids[0] == image_token_id) & valid[0])[0].tolist())
        self.latents = []
        self.next_position = 0
        self.steps = 0
        self.segment = -1
        self.last_phase = None

    def begin(self, input_ids, cache_position, lvr_mode_switch=None,
              last_position_hidden_state=None):
        if input_ids is None or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Tracking requires batch-1 bookkeeping input_ids")
        if cache_position is None or cache_position.ndim != 1:
            raise ValueError("Explicit 1D cache_position is required")
        positions = tuple(cache_position.detach().cpu().tolist())
        q = input_ids.shape[1]
        if positions != tuple(range(self.next_position, self.next_position + q)):
            raise ValueError("Expected contiguous, append-only cache positions")
        mode = False
        if lvr_mode_switch is not None:
            if lvr_mode_switch.shape != (1,) or lvr_mode_switch.dtype != torch.bool:
                raise ValueError("lvr_mode_switch must be bool tensor [1]")
            mode = bool(lvr_mode_switch.item())
        feedback = mode and last_position_hidden_state is not None
        if mode and not feedback:
            raise ValueError("Latent mode requires a feedback hidden state")
        if self.steps == 0:
            if feedback or not torch.equal(input_ids.detach().cpu(), self.prompt_ids):
                raise ValueError("First forward must be the complete processor prompt")
            phase = "prefill"
        else:
            if q != 1:
                raise ValueError("Only single-query cached decoding is supported")
            phase = "latent" if feedback else "text"
        segment = self.segment + int(phase == "latent" and self.last_phase != "latent")
        return StepContext(self.steps, phase, positions,
                           tuple(input_ids[0].detach().cpu().tolist()),
                           ("hidden_state_feedback" if feedback else
                            "multimodal_prefill" if phase == "prefill" and self.visual else
                            "token_embedding"),
                           self.visual, tuple(self.latents),
                           segment if phase == "latent" else None)

    def commit(self, context):
        if context.phase == "latent":
            self.latents.extend(context.query_positions)
            self.segment = context.latent_segment
        self.next_position += len(context.query_positions)
        self.steps += 1
        self.last_phase = context.phase
