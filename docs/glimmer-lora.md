# QEngine Glimmer — LoRA beside the weights

Live LoRA for Muse Glimmer 1.5 (INT4, uncensored Heretic build). The adapter is
computed beside the INT4 weights, which stay exactly as they are — nothing is
merged. This tree (`qengine-glimmer-lora/`) is the LoRA-capable build: its
`server/core/args.py` exposes `--lora DIR` and its `lib/libqglimmer.so` contains
the LoRA loader (`lora_load`, `GLIMMER_LORA`). The kernels come from
`lora_lean/` (LeanSlang, with proofs).

## Current state (2026-12-26)

The systemd quadlet (`~/.config/containers/systemd/qengine.container`) mounts
`qengine-glimmer-disk/` and runs **without** `--lora`. LoRA is off in
production. Do not reintroduce a launcher script — manage it only through the
quadlet.

## Enable an adapter

1. Put a PEFT adapter in `~/models/<adapter>/` with `adapter_config.json` and
   `adapter_model.safetensors`.
2. In the quadlet, point the two mounts at this tree:

   ```
   Volume=%h/models/qengine-glimmer-lora/lib/libqglimmer.so:/app/build_glimmer/libqglimmer.so:ro
   Volume=%h/models/qengine-glimmer-lora/server:/app/server:ro
   ```

3. Append to the `Exec=` line: `--lora /app/models/<adapter>`
4. `systemctl --user daemon-reload && systemctl --user restart qengine`

A successful start logs, e.g.:

```
[glimmer] LoRA /app/models/<adapter>: 1 modules, rank up to 16, ...
```

## Adapter format

- PEFT-written `adapter_config.json` + `adapter_model.safetensors` only
  (pickled adapters are not read). `peft_type: LORA`, `r` 1–256, `lora_alpha`,
  `bias: "none"`.
- Tensor names:
  `base_model.model.model.language_model.layers.<layer>.<module>.lora_A.weight`
  / `.lora_B.weight`, with `A` shape `(r, in)`, `B` shape `(out, r)`.
- Allowed targets: any mix of attention and MLP `_proj` modules of the
  language model's layers. `rsLoRA`, `rank_pattern` and `alpha_pattern` work.
- Refused at start (with the reason): DoRA, trained bias terms,
  `modules_to_save`, embeddings, the head, the image tower.
- One adapter for the whole server, **one card only** — the engine refuses a
  LoRA on more than one card. The quadlet mounts only `/dev/nvidia1` (RTX 3090).
- Disk-cache files belong to the adapter they were written with; switching
  adapters invalidates cached conversations.
- The drafter is unchanged: drafts only propose tokens.

## Verified

2026-12-26, rank-16 adapter on layer 1 `self_attn.o_proj` (in 4096, out 6656),
loaded via the quadlet: health OK and generation correct for both a zero-B
adapter and a nonzero-B adapter. The test adapters were removed afterwards;
the production quadlet was left without `--lora`.

## Source

Full diff against QEngine 2.7.1: `glimmer-disk-cache-and-lora.patch` in this
directory. The disk-cache-only variant is in `../qengine-glimmer-disk/`.
