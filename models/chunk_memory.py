"""Phase 4 Milestone 4B (Task 4-4): Hierarchical persistent chunk long-term memory.

Stores named multi-step procedures taught via verified visual examples or compositional language
without weight retraining. Supports:
- Verification-gated writes (rejects contradictory / high-error / empty episodes).
- Named belief updates (overwriting existing chunks increments version and updates expansion).
- Level-2+ hierarchical composition (`chunk_ref` items referencing existing slots).
- Depth-bounded recursive expansion with cycle detection (`concretize`, `concretize_trace`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch


def _clone_cond_expr(expr: dict) -> dict:
    """Deep-clone a flat or recursive-tree compound condition dict."""
    if "left" in expr and "right" in expr:
        out: dict = {
            "op": int(expr["op"]),
            "left": _clone_cond_expr(expr["left"]),
            "right": _clone_cond_expr(expr["right"]),
            "neg": int(expr.get("neg", 0)),
        }
        if "z_a" in expr:
            out["z_a"] = expr["z_a"].detach().clone()
        return out
    if "sub_expr" in expr:
        out_s: dict = {
            "sub_expr": _clone_cond_expr(expr["sub_expr"]),
            "neg": int(expr.get("neg", 0)),
            "rel_mode": int(expr.get("rel_mode", 0)),
        }
        if "z_a" in expr:
            out_s["z_a"] = expr["z_a"].detach().clone()
        return out_s
    out_f: dict = {
        "lits": [
            {
                "z_c": lit["z_c"].detach().clone(),
                "neg": int(lit["neg"]),
                "rel_mode": int(lit["rel_mode"]),
            }
            if "z_c" in lit
            else _clone_cond_expr(lit)
            for lit in expr["lits"]
        ],
        "ops": list(expr["ops"]),
    }
    if "z_a" in expr:
        out_f["z_a"] = expr["z_a"].detach().clone()
    return out_f


def _collect_zc_leaves(expr: dict) -> list[torch.Tensor]:
    if "z_c" in expr:
        return [expr["z_c"].detach().clone()]
    if "sub_expr" in expr:
        return _collect_zc_leaves(expr["sub_expr"])
    if "left" in expr and "right" in expr:
        return _collect_zc_leaves(expr["left"]) + _collect_zc_leaves(expr["right"])
    out: list[torch.Tensor] = []
    for lt in expr.get("lits", []):
        out.extend(_collect_zc_leaves(lt))
    return out


def _expr_summary_vec(expr: dict, d_model: int = 128) -> torch.Tensor:
    """Build 128D `[mean(z_c_i), z_a]` summary vector from a flat or nested `CondExpr`."""
    z_a = expr["z_a"].detach().clone() if "z_a" in expr else torch.zeros((d_model // 2,))
    zcs = _collect_zc_leaves(expr)
    if zcs:
        zc_mean = torch.stack(zcs, dim=0).mean(dim=0).to(z_a.device)
    else:
        zc_mean = torch.zeros(d_model - z_a.shape[-1], dtype=z_a.dtype, device=z_a.device)
    vec = torch.cat([zc_mean, z_a], dim=-1)
    if vec.shape[-1] != d_model:
        raise ValueError(f"Expected summary vec dim={d_model}, got {vec.shape[-1]}")
    return vec


def _collect_algo_refs(algo_dict: dict) -> list[int]:
    """Collect all `chunk_ref` slot IDs inside a serialized `AlgoProgram` dict."""
    refs: list[int] = []
    for key in ("items", "then_items", "else_items", "body_items"):
        for sub in algo_dict.get(key, []) or []:
            k = sub.get("kind")
            if k == "chunk_ref" and sub.get("ref_slot_id") is not None:
                refs.append(int(sub["ref_slot_id"]))
            elif k == "algo" and isinstance(sub.get("algo_prog"), dict):
                refs.extend(_collect_algo_refs(sub["algo_prog"]))
    return refs


def _collect_algo_leaf_vecs(algo_dict: dict, d_model: int = 128) -> list[torch.Tensor]:
    """Collect summary/leaf 128D vectors inside a serialized `AlgoProgram` dict."""
    vecs: list[torch.Tensor] = []
    guard = algo_dict.get("guard")
    if isinstance(guard, dict):
        if isinstance(guard.get("z_c"), torch.Tensor):
            zc = guard["z_c"].detach().clone()
            vecs.append(torch.cat([zc, torch.zeros_like(zc)], dim=-1)[:d_model])
        elif isinstance(guard.get("cond_expr"), dict):
            vecs.append(_expr_summary_vec(guard["cond_expr"], d_model=d_model))
    for key in ("items", "then_items", "else_items", "body_items"):
        for sub in algo_dict.get(key, []) or []:
            k = sub.get("kind")
            if k == "leaf":
                if isinstance(sub.get("z"), torch.Tensor):
                    vecs.append(sub["z"].detach().clone())
                elif isinstance(sub.get("cond_expr"), dict):
                    vecs.append(_expr_summary_vec(sub["cond_expr"], d_model=d_model))
            elif k == "algo" and isinstance(sub.get("algo_prog"), dict):
                vecs.extend(_collect_algo_leaf_vecs(sub["algo_prog"], d_model=d_model))
    return vecs


def _clone_algo_dict(algo_dict: dict) -> dict:
    """Deep-clone a serialized `AlgoProgram` dict including embedded tensors."""
    out: dict = {}
    for k, v in algo_dict.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().clone()
        elif isinstance(v, dict):
            if "lits" in v or ("left" in v and "right" in v) or "sub_expr" in v:
                out[k] = _clone_cond_expr(v)
            else:
                out[k] = _clone_algo_dict(v)
        elif isinstance(v, list):
            out[k] = [_clone_algo_dict(el) if isinstance(el, dict) else el for el in v]
        else:
            out[k] = v
    return out


@dataclass
class ProgramItem:
    """Single element inside a stored chunk: `leaf`, `chunk_ref`, or `algo` control-flow AST."""

    kind: Literal["leaf", "chunk_ref", "algo"]
    z: torch.Tensor | None = None
    ref_slot_id: int | None = None
    cond_expr: dict | None = None
    algo_prog: dict | None = None


@dataclass
class ChunkSlot:
    """One named slot in `DynamicChunkMemory`."""

    slot_id: int
    name: str
    name_codes: list[int]
    program_items: list[ProgramItem]
    chunk_vec: torch.Tensor
    version: int = 1
    origin: str = "taught"
    description: str = ""


class DynamicChunkMemory:
    """Session-persistent, verification-gated hierarchical chunk memory (zero weight updates)."""

    def __init__(self, d_model: int = 128) -> None:
        self.d_model = d_model
        self.slots: list[ChunkSlot] = []

    def __len__(self) -> int:
        return len(self.slots)

    def find_by_name(self, name: str) -> int | None:
        """Return `slot_id` matching exact Unicode code sequence `[ord(c) for c in name]`, or None."""
        codes = [ord(ch) for ch in name]
        for slot in self.slots:
            if slot.name_codes == codes:
                return slot.slot_id
        return None

    def slot_names(self) -> list[str]:
        """Return stored chunk names ordered by `slot_id`."""
        return [s.name for s in self.slots]

    def _would_create_cycle(self, target_slot_id: int, items: list[ProgramItem]) -> bool:
        """DFS reachability check: return True if `items` for `target_slot_id` reaches `target_slot_id`."""
        stack: list[int] = []
        for it in items:
            if it.kind == "chunk_ref" and it.ref_slot_id is not None:
                stack.append(int(it.ref_slot_id))
            elif it.kind == "algo" and isinstance(it.algo_prog, dict):
                stack.extend(_collect_algo_refs(it.algo_prog))
        seen: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur == target_slot_id:
                return True
            if cur in seen:
                continue
            seen.add(cur)
            if 0 <= cur < len(self.slots):
                for it in self.slots[cur].program_items:
                    if it.kind == "chunk_ref" and it.ref_slot_id is not None:
                        stack.append(int(it.ref_slot_id))
                    elif it.kind == "algo" and isinstance(it.algo_prog, dict):
                        stack.extend(_collect_algo_refs(it.algo_prog))
        return False

    def _validate_items(self, items: list[ProgramItem]) -> bool:
        if not items:
            return False
        for it in items:
            if it.kind == "leaf":
                has_z = it.z is not None and it.z.shape[-1] == self.d_model
                has_expr = it.cond_expr is not None and (
                    ("lits" in it.cond_expr and len(it.cond_expr["lits"]) >= 1)
                    or ("left" in it.cond_expr and "right" in it.cond_expr)
                    or ("sub_expr" in it.cond_expr)
                )
                if not (has_z or has_expr):
                    return False
            elif it.kind == "chunk_ref":
                if it.ref_slot_id is None or not (0 <= it.ref_slot_id < len(self.slots)):
                    return False
            elif it.kind == "algo":
                if not isinstance(it.algo_prog, dict) or "root_kind" not in it.algo_prog:
                    return False
                for sid in _collect_algo_refs(it.algo_prog):
                    if not (0 <= sid < len(self.slots)):
                        return False
            else:
                return False
        return True

    @staticmethod
    def _copy_item(it: ProgramItem, d_model: int) -> ProgramItem:
        if it.kind == "leaf":
            expr_c = _clone_cond_expr(it.cond_expr) if it.cond_expr is not None else None
            if it.z is not None:
                z_c = it.z.detach().clone()
            elif expr_c is not None:
                z_c = _expr_summary_vec(expr_c, d_model=d_model)
            else:
                raise ValueError("Leaf ProgramItem requires `z` or `cond_expr`")
            return ProgramItem(kind="leaf", z=z_c, cond_expr=expr_c)
        if it.kind == "algo":
            assert it.algo_prog is not None
            return ProgramItem(
                kind="algo",
                z=it.z.detach().clone() if it.z is not None else None,
                algo_prog=_clone_algo_dict(it.algo_prog),
            )
        assert it.ref_slot_id is not None
        return ProgramItem(kind="chunk_ref", ref_slot_id=int(it.ref_slot_id))

    def register_chunk(
        self,
        name: str,
        items: list[ProgramItem],
        verify_err: float | None = None,
        is_contra: bool = False,
        tau_write: float = 0.20,
        chunk_vec: torch.Tensor | None = None,
        origin: str = "taught",
        description: str = "",
    ) -> tuple[bool, int | None]:
        """Verification-gated chunk creation or belief-update overwrite."""
        if not name or is_contra:
            return False, None
        if verify_err is not None and (not math.isfinite(float(verify_err)) or float(verify_err) >= float(tau_write)):
            return False, None
        if not self._validate_items(items):
            return False, None

        copied_items = [self._copy_item(it, self.d_model) for it in items]

        existing_id = self.find_by_name(name)
        if existing_id is not None:
            if self._would_create_cycle(existing_id, copied_items):
                return False, None
            # Expand leaves temporarily (using new items for existing_id) to compute chunk_vec if needed
            if chunk_vec is None:
                leaves = self._expand_items(copied_items, visiting={existing_id}, depth=0, max_depth=8, max_steps=64)
                c_vec = torch.stack(leaves, dim=0).mean(dim=0)
            else:
                c_vec = chunk_vec.detach().clone()
            old = self.slots[existing_id]
            self.slots[existing_id] = ChunkSlot(
                slot_id=existing_id,
                name=name,
                name_codes=[ord(ch) for ch in name],
                program_items=copied_items,
                chunk_vec=c_vec,
                version=old.version + 1,
                origin=origin,
                description=description or old.description,
            )
            return True, existing_id

        slot_id = len(self.slots)
        if chunk_vec is None:
            leaves = self._expand_items(copied_items, visiting={slot_id}, depth=0, max_depth=8, max_steps=64)
            c_vec = torch.stack(leaves, dim=0).mean(dim=0)
        else:
            c_vec = chunk_vec.detach().clone()

        self.slots.append(
            ChunkSlot(
                slot_id=slot_id,
                name=name,
                name_codes=[ord(ch) for ch in name],
                program_items=copied_items,
                chunk_vec=c_vec,
                version=1,
                origin=origin,
                description=description,
            )
        )
        return True, slot_id

    def bind_alias(self, target: int | str, alias: str) -> tuple[bool, int | None]:
        """Bind a new user/language alias name to an existing (e.g. `auto_macro`) slot via `chunk_ref`."""
        if not alias:
            return False, None
        sid = int(target) if isinstance(target, int) else self.find_by_name(target)
        if sid is None or not (0 <= sid < len(self.slots)):
            return False, None
        src = self.slots[sid]
        desc = src.description or f"alias of {src.name}"
        return self.register_chunk(
            name=alias,
            items=[ProgramItem(kind="chunk_ref", ref_slot_id=sid)],
            verify_err=0.0,
            origin="alias",
            description=desc,
        )

    def register_from_wm_result(
        self,
        name: str,
        wm_res: dict[str, torch.Tensor | list[list[torch.Tensor]]],
        ep_idx: int = 0,
        tau_write: float = 0.35,
    ) -> tuple[bool, int | None]:
        """Extract verified program for episode `ep_idx` from `MultiStepWorkingMemory.solve` output."""
        is_c = bool(wm_res["is_contra"][ep_idx].item())
        err = float(wm_res["best_err"][ep_idx].item())
        sup_acc = float(wm_res["best_sup_acc"][ep_idx].item())
        if is_c or sup_acc < 0.999 or err >= float(tau_write):
            return False, None
        n_steps = int(wm_res["pred_steps"][ep_idx].item())
        progs = wm_res["programs"][ep_idx, :n_steps]
        items = [ProgramItem(kind="leaf", z=progs[t]) for t in range(n_steps)]
        return self.register_chunk(name=name, items=items, verify_err=err, is_contra=False, tau_write=tau_write)

    def register_from_cond_result(
        self,
        name: str,
        cond_res: dict,
        ep_idx: int = 0,
        tau_write: float = 0.10,
    ) -> tuple[bool, int | None]:
        """Extract verified compound condition expression for episode `ep_idx` from `CompoundLogicReasoner.solve`."""
        is_c = bool(cond_res["is_contra"][ep_idx].item())
        err = float(cond_res["best_err"][ep_idx].item())
        if is_c or err >= float(tau_write):
            return False, None
        expr = cond_res["best_exprs"][ep_idx]
        item = ProgramItem(kind="leaf", z=_expr_summary_vec(expr, self.d_model), cond_expr=_clone_cond_expr(expr))
        return self.register_chunk(name=name, items=[item], verify_err=err, is_contra=False, tau_write=tau_write)

    def _expand_leaf_items(
        self,
        items: list[ProgramItem],
        visiting: set[int],
        depth: int,
        max_depth: int,
        max_steps: int,
        out: list[ProgramItem] | None = None,
    ) -> list[ProgramItem]:
        if depth > max_depth:
            raise ValueError(f"Chunk expansion exceeded max_depth={max_depth}")
        res = [] if out is None else out
        for it in items:
            if it.kind == "leaf":
                if it.z is None and it.cond_expr is None:
                    raise ValueError("Leaf ProgramItem missing tensor z and cond_expr")
                res.append(self._copy_item(it, self.d_model))
                if len(res) > max_steps:
                    raise ValueError(f"Chunk expansion exceeded max_steps={max_steps}")
            elif it.kind == "algo":
                if it.z is not None:
                    res.append(ProgramItem(kind="leaf", z=it.z.detach().clone()))
                else:
                    assert it.algo_prog is not None
                    vecs = _collect_algo_leaf_vecs(it.algo_prog, d_model=self.d_model)
                    mean_v = torch.stack(vecs, dim=0).mean(dim=0) if vecs else torch.zeros((self.d_model,))
                    res.append(ProgramItem(kind="leaf", z=mean_v))
            else:
                sid = it.ref_slot_id
                if sid is None or not (0 <= sid < len(self.slots)):
                    raise ValueError(f"Invalid chunk_ref slot_id={sid}")
                if sid in visiting:
                    raise ValueError(f"Cycle detected during chunk expansion at slot_id={sid}")
                visiting.add(sid)
                self._expand_leaf_items(
                    self.slots[sid].program_items,
                    visiting=visiting,
                    depth=depth + 1,
                    max_depth=max_depth,
                    max_steps=max_steps,
                    out=res,
                )
                visiting.remove(sid)
        return res

    def _expand_items(
        self,
        items: list[ProgramItem],
        visiting: set[int],
        depth: int,
        max_depth: int,
        max_steps: int,
        out: list[torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        leaf_items = self._expand_leaf_items(
            items, visiting=visiting, depth=depth, max_depth=max_depth, max_steps=max_steps
        )
        res = [] if out is None else out
        for it in leaf_items:
            assert it.z is not None
            res.append(it.z)
        return res

    def concretize_items(self, slot_id: int, max_depth: int = 4, max_steps: int = 16) -> list[ProgramItem]:
        """Recursively flatten `slot_id` into leaf `ProgramItem`s preserving `z` and `cond_expr`."""
        if not (0 <= slot_id < len(self.slots)):
            raise IndexError(f"slot_id {slot_id} out of range (size={len(self.slots)})")
        return self._expand_leaf_items(
            self.slots[slot_id].program_items,
            visiting={slot_id},
            depth=0,
            max_depth=max_depth,
            max_steps=max_steps,
        )

    def concretize(self, slot_id: int, max_depth: int = 4, max_steps: int = 16) -> list[torch.Tensor]:
        """Recursively flatten `slot_id` into primitive 128D `leaf` vectors with cycle/depth guards."""
        return [it.z for it in self.concretize_items(slot_id, max_depth=max_depth, max_steps=max_steps) if it.z is not None]

    def concretize_trace(
        self, slot_id: int, max_depth: int = 4, _visiting: set[int] | None = None, _depth: int = 0
    ) -> dict:
        """Return nested expansion tree dict for UI/HTML trace inspection."""
        if not (0 <= slot_id < len(self.slots)):
            raise IndexError(f"slot_id {slot_id} out of range")
        if _depth > max_depth:
            raise ValueError(f"Chunk trace exceeded max_depth={max_depth}")
        visiting = {slot_id} if _visiting is None else set(_visiting) | {slot_id}
        slot = self.slots[slot_id]
        children: list[dict] = []
        for idx_it, it in enumerate(slot.program_items):
            if it.kind == "leaf":
                assert it.z is not None
                entry: dict = {
                    "kind": "leaf",
                    "step_index": idx_it,
                    "norm": round(float(it.z.norm().item()), 3),
                    "is_compound": it.cond_expr is not None,
                }
                if it.cond_expr is not None:
                    if "ops" in it.cond_expr:
                        entry["ops"] = list(it.cond_expr["ops"])
                        entry["n_lits"] = len(it.cond_expr["lits"])
                    elif "op" in it.cond_expr:
                        entry["ops"] = [int(it.cond_expr["op"])]
                        entry["n_lits"] = 2
                children.append(entry)
            elif it.kind == "algo":
                assert it.algo_prog is not None
                children.append(
                    {
                        "kind": "algo",
                        "step_index": idx_it,
                        "root_kind": it.algo_prog.get("root_kind", "algo"),
                    }
                )
            else:
                sid = it.ref_slot_id
                assert sid is not None
                if sid in visiting:
                    raise ValueError(f"Cycle detected at slot_id={sid}")
                children.append(self.concretize_trace(sid, max_depth=max_depth, _visiting=visiting, _depth=_depth + 1))
        return {
            "kind": "chunk",
            "slot_id": slot.slot_id,
            "name": slot.name,
            "version": slot.version,
            "children": children,
        }
