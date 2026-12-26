import GlimmerLora
open GlimmerLora

/-- LeanSlang has no node for target intrinsics: these three are the engine's functions, by name. -/
def intrinsics : String := "__target_intrinsic(cuda, \"engine_bf16($0)\") uint engine_bf16(float a);
__target_intrinsic(cuda, \"engine_scale($0)\") float engine_scale(float amax);
__target_intrinsic(cuda, \"engine_silu($0)\") float engine_silu(float a);

"
/-- `rawPiece`, of which Proofs.lean says that it is one to one: the loader's table. -/
def table : String := "constexpr unsigned char LORA_RAW_PIECE[68][2] = {" ++
  String.intercalate ", " ((List.range 68).map fun s => s!"\{{(rawPiece s).1}, {(rawPiece s).2}}") ++ "};"
def main (args : List String) : IO Unit :=
  if args = ["table"] then IO.println table else IO.print (intrinsics ++ LeanSlang.emit loraModule)
