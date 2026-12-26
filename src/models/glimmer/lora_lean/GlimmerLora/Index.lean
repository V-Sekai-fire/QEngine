import LeanSlang
/-!
# Addresses of the LoRA kernels
Every address a kernel computes is an `Ix`. `Ix.eval` is what the theorems (`Proofs.lean`) speak about, `Ix.slang` is what the
kernel gets (`Kernels.lean`): one definition for both.
-/
namespace GlimmerLora
open LeanSlang

inductive Ix
  | lit (n : Nat)
  | var (name : String)
  | add (a b : Ix)
  | mul (a b : Ix)
  | div (a b : Ix)
  | mod (a b : Ix)

namespace Ix
abbrev Env := String → Nat
@[simp] def eval (e : Env) : Ix → Nat
  | lit n => n
  | var s => e s
  | add a b => a.eval e + b.eval e
  | mul a b => a.eval e * b.eval e
  | div a b => a.eval e / b.eval e
  | mod a b => a.eval e % b.eval e
def slang : Ix → SlangExpr
  | lit n => .litUint n
  | var s => .var s
  | add a b => .bin "+" a.slang b.slang
  | mul a b => .bin "*" a.slang b.slang
  | div a b => .bin "/" a.slang b.slang
  | mod a b => .bin "%" a.slang b.slang
end Ix
instance : Add Ix := ⟨.add⟩
instance : Mul Ix := ⟨.mul⟩
instance : Div Ix := ⟨.div⟩
instance : Mod Ix := ⟨.mod⟩
instance (n : Nat) : OfNat Ix n := ⟨.lit n⟩
@[simp] theorem eval_add (e : Ix.Env) (a b : Ix) : (a + b).eval e = a.eval e + b.eval e := rfl
@[simp] theorem eval_mul (e : Ix.Env) (a b : Ix) : (a * b).eval e = a.eval e * b.eval e := rfl
@[simp] theorem eval_div (e : Ix.Env) (a b : Ix) : (a / b).eval e = a.eval e / b.eval e := rfl
@[simp] theorem eval_mod (e : Ix.Env) (a b : Ix) : (a % b).eval e = a.eval e % b.eval e := rfl
@[simp] theorem eval_ofNat (e : Ix.Env) (n : Nat) : (OfNat.ofNat n : Ix).eval e = n := rfl

def x (s : String) : Ix := .var s
@[simp] theorem eval_x (e : Ix.Env) (s : String) : (x s).eval e = e s := rfl

/-! Common: block `gid` is part `gid % parts` of token `gid / parts`; a thread takes unit `step * 256 + tid`. -/
def token : Ix := x "gid" / x "parts"
def part : Ix := x "gid" % x "parts"

/-! `lora_down`: 8 ranks a block; a unit is 8 columns (8 bf16 of A, 8 int8 of the row, both in the order of `x_pos`). -/
def downUnit : Ix := x "step" * 256 + x "tid"
def downA : Ix := (x "first" + x "j") * x "units" + x "unit"
def downQ : Ix := x "t" * x "units" + x "unit"
def downZ : Ix := x "t" * x "ranks" + (x "first" + x "j")

/-- The partial sum i of a stretch of 32 lanes: thread tid (0 .. 63) adds stretch tid / 8 of rank tid % 8. -/
def laneOf : Ix := x "tid" / 8 * 32 + x "i"

/-! `lora_up`: a thread has the word of the rows 2 w, 2 w + 1. -/
def upWord : Ix := x "part" * 256 + x "tid"
def upY : Ix := x "t" * x "stride" + x "w"
def upB : Ix := (x "row0" + x "row") * x "half" + x "j"
/-- z of the word's first rank (its second one lies behind it). -/
def upZ : Ix := x "t" * x "ranks" + (x "off" + x "j" * 2)
def upOff : Ix := (x "row0" + x "row") / 8

/-! `lora_glu`: word w of the output (columns 2 w, 2 w + 1) from the gate word and the up word of the pair: rows of 8 in turn. -/
def gluGate : Ix := x "w" / 4 * 8 + x "w" % 4
def gluUp : Ix := x "w" / 4 * 8 + x "w" % 4 + 4
end GlimmerLora
