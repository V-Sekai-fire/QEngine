import Lake
open Lake DSL

package GlimmerLora where

require LeanSlang from git
  "https://github.com/V-Sekai-fire/lean-slang.git" @ "v0.0.5"

lean_lib GlimmerLora where

@[default_target] lean_exe emit_lora where
  root := `EmitLora
