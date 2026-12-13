import Frontend
import Lean.Data.Json

open Lean System

structure AuditRow where
  target : Option String := none
  file : String
  kernel_name : Option String := none
  parse_ok : Bool := false
  ntid : Option Nat := none
  num_params : Option Nat := none
  num_instrs : Option Nat := none
  num_strong_mem_ops : Option Nat := none
  num_shared_vars : Option Nat := none
  translate_ok : Bool := false
  unsupported_instrs_or_error : List String := []
  deriving ToJson

def audit (file : FilePath) : IO AuditRow := do
  let source ← IO.FS.readFile file
  let mut row : AuditRow := { file := file.toString }
  -- These single-entry dumps put their target and entry before the body.
  -- Lex just the header for metadata so a malformed body does not hide them.
  let header := String.intercalate "\n" <|
    (source.splitOn "\n").takeWhile (fun line => !line.trimAscii.startsWith "{")
  if let .ok (target, toks) := Frontend.tokens header then
    let entry := (toks.toList.dropWhile (fun t => t.1 != .word ".entry"))[1]?
    let name := entry.bind fun t => match t.1 with
      | .word name => some name
      | _ => none
    row := { row with target := some target, kernel_name := name }
  match Frontend.parseModule source with
  | .error err =>
    return { row with unsupported_instrs_or_error := (err :: Frontend.problems source).eraseDups }
  | .ok parsed =>
    row := { row with parse_ok := true }
    let [kernel] := parsed.kernels
      | return { row with
          unsupported_instrs_or_error := [s!"expected one entry, found {parsed.kernels.length}"] }
    let (translated, errors) := match kernel.translatedE with
      | .ok _ => (true, [])
      | .error err => (false, [err])
    return { row with
      kernel_name := some kernel.name
      ntid := kernel.ntid
      num_params := some kernel.params.length
      num_instrs := some kernel.origSize
      num_strong_mem_ops := some ((kernel.strong.filter (fun site => site.1 < kernel.origSize)).length)
      num_shared_vars := some kernel.shared.length
      translate_ok := translated
      unsupported_instrs_or_error := errors }

def AuditRow.markdown (r : AuditRow) : String :=
  let num (n : Option Nat) := (n.map toString).getD "—"
  let status (b : Bool) := if b then "yes" else "no"
  let lift := if r.parse_ok then status r.translate_ok else "not run"
  let errors := String.intercalate "<br>" (r.unsupported_instrs_or_error.map fun e =>
    ((e.replace "&" "&amp;").replace "<" "&lt;").replace "|" "&#124;")
  s!"| {r.target.getD "—"} | {r.file} | {r.kernel_name.getD "—"} | {status r.parse_ok} | {num r.ntid} | {num r.num_params} | {num r.num_instrs} | {num r.num_strong_mem_ops} | {num r.num_shared_vars} | {lift} | {errors} |"

def main (args : List String) : IO Unit := do
  let output : FilePath ← match args with
    | [] => pure "reports"
    | [dir] => pure ⟨dir⟩
    | _ => throw (IO.userError "usage: PtxLiftAudit.lean [output-directory]")
  let mut rows := #[]
  for target in ["sm90", "sm100", "sm103"] do
    let entries ← (FilePath.mk "reports/ptx_dumps" / target).readDir
    for entry in entries.qsort (fun a b => a.fileName < b.fileName) do
      if entry.path.extension == some "ptx" then
        rows := rows.push (← audit entry.path)
  let parsed := (rows.filter (·.parse_ok)).size
  let lifted := (rows.filter (·.translate_ok)).size
  IO.FS.createDirAll output
  IO.FS.writeFile (output / "tensorlean_ptx_lift_audit.json")
    ((toJson rows).pretty ++ "\n")
  IO.FS.writeFile (output / "tensorlean_ptx_lift_audit.md") (String.intercalate "\n" <|
    [ "# TensorLean PTX lift audit", ""
    , s!"Processed {rows.size} original PTX files. Parsed {parsed}; lifted {lifted}."
    , ""
    , "The runner passes unchanged file contents to `Frontend.parseModule`. On success, `Kernel.translatedE` calls the real CFG lifter. On failure, `Frontend.problems` supplies diagnostics and no lift is attempted."
    , ""
    , "The target and entry come from lexing the dump header. Counts are for original instruction sites, excluding copies and synthetic sites. A dash means no parsed kernel metric; JSON uses null. `translate_ok: false` also covers cases that could not reach the lifter."
    , ""
    , "| Target | File | Kernel | Parsed | NTID | Params | Instructions | Strong ops | Shared vars | Lifted | Diagnostics |"
    , "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |"
    ] ++ rows.toList.map AuditRow.markdown ++ [""])
