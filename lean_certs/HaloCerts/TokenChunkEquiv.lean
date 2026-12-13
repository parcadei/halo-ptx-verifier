module

public import HaloSpec

@[expose] public section

namespace HaloCerts.TokenChunkEquiv

universe u v
variable {Doc : Type u} {Token : Type v}

theorem encode_append (encode : Doc → List Token) (left right : List Doc) :
    encodeDocuments encode (left ++ right) =
      encodeDocuments encode left ++ encodeDocuments encode right := by
  exact List.flatMap_append

theorem encode_chunks_equiv (encode : Doc → List Token) (chunks : List (List Doc)) :
    (chunks.map (encodeDocuments encode)).flatten = encodeDocuments encode chunks.flatten := by
  induction chunks with
  | nil => rfl
  | cons chunk rest =>
    simp [encode_append, *]

end HaloCerts.TokenChunkEquiv

end
