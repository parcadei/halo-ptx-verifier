module

public import HaloSpec

@[expose] public section

namespace HaloCerts.PtxMbarSync

theorem flipped_phase_mismatch (s : State) (h : s.stage = .flipped) :
    barPhase s ≠ phase s.tile := by
  simp only [barPhase, consumerTile, h, ite_true, phase]
  cases phase s.tile <;> decide

theorem no_sync_reachable_deadlock :
    ∃ s, Reachable false 0 s ∧ s.tile = 0 ∧ consumerTile s = 1 ∧ barPhase s = phase 1 ∧
      s.passed elected = true ∧
      (∀ lane : Lane, lane ≠ elected → s.passed lane = false) ∧ deadlocked false s := by
  let passed := passWait (start 0) elected
  let loaded := { passed with stage := .loaded }
  let flipped := { loaded with stage := .flipped }
  have rWait : Reachable false 0 passed := .step .initial (.wait elected rfl rfl)
  have rLoad : Reachable false 0 loaded := rWait.step (.tmaLoad rfl rfl (by simp))
  refine ⟨flipped, rLoad.step (.consumerFlip rfl), rfl, rfl, rfl, rfl, ?_, ?_⟩
  · intro lane h
    simp [flipped, loaded, passed, passWait, start, h]
  · rintro ⟨t, step⟩
    cases step with
    | wait _ h _ => exact flipped_phase_mismatch flipped rfl h
    | tmaLoad h _ _ => cases h
    | consumerFlip h => cases h
    | nextTile _ all => have h := all (1 : Lane); cases h

theorem syncwarp_load_requires_all (s t : State) (step : Step true s t)
    (waiting : s.stage = .waiting) (loaded : t.stage = .loaded) : allPassed s := by
  cases step with
  | tmaLoad _ _ all => exact all rfl
  | wait _ _ _ => exact absurd loaded (by simp [passWait, waiting])
  | consumerFlip fromLoad => rw [fromLoad] at waiting; cases waiting
  | nextTile fromFlip _ => rw [fromFlip] at waiting; cases waiting

theorem syncwarp_phase_invariant (w : Nat) (s : State) (reach : Reachable true w s) :
    s.stage ≠ .waiting → allPassed s := by
  induction reach with
  | initial => simp [start]
  | step _ move ih =>
    cases move with
    | wait lane _ _ =>
      intro notWaiting t
      have old := ih notWaiting t
      simp [passWait, old]
    | tmaLoad waiting electedPassed all =>
      intro _
      have transition := Step.tmaLoad (syncwarp := true) waiting electedPassed all
      have passed := syncwarp_load_requires_all _ _ transition waiting rfl
      exact passed
    | consumerFlip loaded =>
      intro _
      exact ih (by rw [loaded]; decide)
    | nextTile _ _ => simp [start]

theorem syncwarp_deadlock_free (w : Nat) (s : State) (reach : Reachable true w s) :
    ∃ t, Step true s t := by
  have invariant := syncwarp_phase_invariant w s reach
  cases stage : s.stage with
  | waiting =>
    by_cases all : allPassed s
    · exact ⟨_, .tmaLoad stage (all elected) (fun _ => all)⟩
    · simp only [allPassed, Classical.not_forall] at all
      obtain ⟨lane, pending⟩ := all
      have ready : barPhase s = phase s.tile := by simp [barPhase, consumerTile, stage]
      exact ⟨_, .wait lane ready (by simpa using pending)⟩
  | loaded => exact ⟨_, .consumerFlip stage⟩
  | flipped =>
    exact ⟨_, .nextTile stage (invariant (by rw [stage]; decide))⟩

end HaloCerts.PtxMbarSync

end
