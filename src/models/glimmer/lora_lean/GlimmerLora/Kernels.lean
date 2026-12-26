import GlimmerLora.Index
/-!
# The LoRA kernels
`lora_down`: z = A x of every token; `lora_up`: y = src + B z; `lora_glu`: silu(gate + B z) * (up + B z), as the engine's E_GLU.
`src` are the fp32 sums of the INT4 product (E_RAW), not its bf16 rows: a LoRA's share is often less than half a step of bf16, and
would be rounded away in every column. So there is one rounding, as without a LoRA, and with B = 0 the result has the engine's own bits.
Rows of 8 bf16 (A) or 2 bf16 (B, y) are read as words. A token's sums are always added in the same order, so its bits do not
depend on the other tokens of the step.
-/
namespace GlimmerLora
open LeanSlang

abbrev E := SlangExpr
abbrev C := SlangStmt
instance : Add E := ⟨.bin "+"⟩
instance : Mul E := ⟨.bin "*"⟩
instance : Div E := ⟨.bin "/"⟩
def v (s : String) : E := .var s
def n (k : Nat) : E := .litUint k
def f (s : String) : E := .var s                             -- a float literal, as written
def call (g : String) (a : List E) : E := .call g a
def at_ (b : String) (i : E) : E := .index (v b) i
def mem (e : E) (m : String) : E := .member e m
def op (o : String) (a b : E) : E := .bin o a b
def F : SlangType := .scalar .float
def U : SlangType := .scalar .uint
def letF (s : String) (e : E) : C := .declInit F s e
def letU (s : String) (e : E) : C := .declInit U s e
def set (a b : E) : C := .assign a b
def buf (s t : String) : SlangBinding := ⟨s, .named s!"uniform StructuredBuffer<{t}>", .none, none, none, .qIn⟩
def rw_ (s t : String) : SlangBinding := ⟨s, .named s!"uniform RWStructuredBuffer<{t}>", .none, none, none, .qIn⟩
def num (s : String) : SlangBinding := ⟨s, .named "uniform uint", .none, none, none, .qIn⟩
def entry (name : String) (ps : List SlangBinding) (body : List C) : SlangFunctionDecl :=
  { attrs := [.shaderCompute, .numthreads 256 1 1], name := name,
    params := [⟨"group", .vec .uint 3, .svGroupId, none, none, .qIn⟩, ⟨"thread", .vec .uint 3, .svGroupThreadId, none, none, .qIn⟩] ++ ps,
    body := [letU "gid" (mem (v "group") "x"), letU "tid" (mem (v "thread") "x")] ++ body }

/-- The two bf16 of a word. -/
def lo16 (w : E) : E := call "asfloat" [op "<<" w (n 16)]
def hi16 (w : E) : E := call "asfloat" [op "&" w (n 0xffff0000)]
def fma (a b c : E) : E := call "fma" [a, b, c]
/-- Byte e of a word as a signed number. -/
def byte (w : E) (e : Nat) : E := call "float" [op ">>" (call "int" [op "<<" w (n (24 - 8 * e))]) (n 24)]

/-! The engine's own functions (kernels/format.cuh): `intrinsics` in EmitLora.lean binds these names to them. -/
def toBf16 (a : E) : E := call "engine_bf16" [a]
def rowScale (amax : E) : E := call "engine_scale" [amax]
def silu (a : E) : E := call "engine_silu" [a]
def barrier : C := .expr (call "GroupMemoryBarrierWithGroupSync" [])

def ranksOfBlock : Nat := 8
def xyzw : List String := ["x", "y", "z", "w"]
def down : SlangFunctionDecl := entry "lora_down"
  [buf "a" "uint4", buf "q" "uint2", buf "amax" "float", buf "gain" "float", rw_ "z" "float", num "units", num "ranks", num "parts"]
  ([letU "t" token.slang, letU "first" (part.slang * n ranksOfBlock), .declareArray F "sum" ranksOfBlock,
    .forCount "j" (n 0) (n ranksOfBlock) [set (at_ "sum" (v "j")) (f "0.0")],
    .forCount "step" (n 0) ((v "units" + n 255) / n 256) [
      letU "unit" downUnit.slang,
      .ifNoElse (op "<" (v "unit") (v "units")) ([
        .declInit (.vec .uint 2) "c" (at_ "q" downQ.slang)]
        ++ (List.range 8).map (fun e => letF s!"q{e}" (byte (mem (v "c") (if e < 4 then "x" else "y")) (e % 4)))
        ++ [.forCount "j" (n 0) (n ranksOfBlock) ([
          .declInit (.vec .uint 4) "w" (at_ "a" downA.slang), letF "p" (at_ "sum" (v "j"))]
          ++ (List.range 4).flatMap (fun h => [
            set (v "p") (fma (lo16 (mem (v "w") xyzw[h]!)) (v s!"q{2 * h}") (v "p")),
            set (v "p") (fma (hi16 (mem (v "w") xyzw[h]!)) (v s!"q{2 * h + 1}") (v "p"))])
          ++ [set (at_ "sum" (v "j")) (v "p")])])],
    -- 256 partial sums of a rank: 8 stretches of 32, a thread each; then the 8
    .forCount "j" (n 0) (n ranksOfBlock) [set (.index (at_ "lanes" (v "j")) (v "tid")) (at_ "sum" (v "j"))],
    barrier,
    .ifNoElse (op "<" (v "tid") (n 64)) [
      letF "s" (f "0.0"),
      .forCount "i" (n 0) (n 32) [set (v "s") (v "s" + .index (at_ "lanes" (op "%" (v "tid") (n 8))) laneOf.slang)],
      set (.index (at_ "warps" (op "%" (v "tid") (n 8))) (v "tid" / n 8)) (v "s")],
    barrier,
    .ifNoElse (op "<" (v "tid") (n ranksOfBlock)) [
      letU "j" (v "tid"), letF "s" (f "0.0"),
      .forCount "i" (n 0) (n 8) [set (v "s") (v "s" + .index (at_ "warps" (v "j")) (v "i"))],
      set (at_ "z" downZ.slang) (v "s" * (rowScale (at_ "amax" (v "t")) * at_ "gain" (part.slang * n ranksOfBlock + v "j")))]])

/-- d0, d1 += B z for the two rows of word `word` (of the output, or of the stored pair). -/
def addRows (d0 d1 : String) (word : E) : List C :=
  (List.range 2).flatMap fun e =>
    let d := if e = 0 then d0 else d1
    [.forCount "e" (n e) (n (e + 1)) [
      letU "row" (word * n 2 + v "e"), letU "off" (at_ "offs" upOff.slang),
      .forCount "j" (n 0) (v "half") [
        .declInit U "w2" (at_ "b" upB.slang),
        letU "r2" (upZ.slang),
        set (v d) (fma (lo16 (v "w2")) (at_ "z" (v "r2")) (v d)),
        set (v d) (fma (hi16 (v "w2")) (at_ "z" (v "r2" + n 1)) (v d))]]]
def upParams : List SlangBinding := [buf "src" "float", num "from", buf "b" "uint", buf "offs" "uint", buf "z" "float", num "half", num "ranks", num "row0", num "parts", rw_ "y" "uint", num "stride"]
def upHead : List C := [letU "t" token.slang, letU "part" part.slang, letU "w" upWord.slang]
def load (word : Ix) (e : Nat) : E := at_ "src" (v "t" * v "from" + word.slang * n 2 + n e)
def store (a b : E) : C := set (at_ "y" upY.slang) (op "|" a (op "<<" b (n 16)))
def up : SlangFunctionDecl := entry "lora_up" upParams
  (upHead ++ [letF "d0" (load (x "w") 0), letF "d1" (load (x "w") 1)] ++ addRows "d0" "d1" (v "w") ++ [store (toBf16 (v "d0")) (toBf16 (v "d1"))])
def glu : SlangFunctionDecl := entry "lora_glu" (upParams ++ [rw_ "top" "uint"])
  (upHead ++ [letF "g0" (load gluGate 0), letF "g1" (load gluGate 1), letF "u0" (load gluUp 0), letF "u1" (load gluUp 1),
    letU "gw" gluGate.slang, letU "uw" gluUp.slang]
   ++ addRows "g0" "g1" (v "gw") ++ addRows "u0" "u1" (v "uw")
   ++ [letU "h0" (toBf16 (silu (v "g0") * v "u0")), letU "h1" (toBf16 (silu (v "g1") * v "u1")), store (v "h0") (v "h1"),
       -- the block's largest value: 256, 8, 1
       set (at_ "tops" (v "tid")) (op "<<" (call "max" [op "&" (v "h0") (n 0x7fff), op "&" (v "h1") (n 0x7fff)]) (n 16)),
       barrier,
       .ifNoElse (op "<" (v "tid") (n 8)) [
         letU "m" (n 0), .forCount "i" (n 0) (n 32) [set (v "m") (call "max" [v "m", at_ "tops" (v "tid" + v "i" * n 8)])],
         .expr (call "InterlockedMax" [at_ "top" (v "t"), v "m"])]])

def loraModule : SlangShaderModule :=
  { groupShared := [⟨"lanes", F, [8, 256]⟩, ⟨"warps", F, [8, 8]⟩, ⟨"tops", U, [256]⟩], functions := [down, up, glu] }
end GlimmerLora
