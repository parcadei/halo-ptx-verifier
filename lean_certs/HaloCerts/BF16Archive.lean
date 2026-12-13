module

public import HaloSpec

@[expose] public section

namespace HaloCerts.BF16Archive

theorem unpack_pack_exact (sign : BitVec 1) (exp : BitVec 8) (mantissa : BitVec 7) :
    unpack (pack sign exp mantissa) = (sign, exp, mantissa) := by
  simp only [unpack, pack, Prod.mk.injEq]
  have hSign : ((sign ++ exp) ++ mantissa).extractLsb' 15 1 =
      (sign ++ exp).extractLsb' 8 1 :=
    BitVec.extractLsb'_append_eq_of_le (by decide +kernel)
  have hExp : ((sign ++ exp) ++ mantissa).extractLsb' 7 8 =
      (sign ++ exp).extractLsb' 0 8 :=
    BitVec.extractLsb'_append_eq_of_le (by decide +kernel)
  exact ⟨hSign.trans BitVec.extractLsb'_append_eq_left,
    hExp.trans BitVec.extractLsb'_append_eq_right, BitVec.extractLsb'_append_eq_right⟩

theorem pack_unpack_exact (bits : BitVec 16) :
    let (sign, exp, mantissa) := unpack bits
    pack sign exp mantissa = bits := by
  simp only [unpack, pack]
  have h : bits.extractLsb' 15 1 ++ bits.extractLsb' 7 8 = bits.extractLsb' 7 9 :=
    BitVec.extractLsb'_append_extractLsb'_eq_extractLsb' (by decide +kernel)
  rw [h]
  exact BitVec.extractLsb'_append_extractLsb'

end HaloCerts.BF16Archive
