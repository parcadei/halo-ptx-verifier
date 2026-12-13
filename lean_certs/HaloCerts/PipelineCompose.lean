module

public import HaloSpec
import Std

@[expose] public section

namespace HaloCerts.PipelineCompose

theorem frame_preserved_across_kernel (write : Span) (before after : Memory)
    (hw : WritesOnly write before after) (addr : Nat) (outside : ¬ write.contains addr) :
    after addr = before addr := by
  by_cases h : before addr = after addr
  · exact h.symm
  · exact False.elim (outside (hw addr h))

theorem framed_steps_preserve {live : Span} {before after : Memory}
    (steps : FramedSteps live before after) (addr : Nat) (inside : live.contains addr) :
    after addr = before addr := by
  induction steps with
  | done => rfl
  | step writes frame _ ih =>
    exact ih.trans (frame_preserved_across_kernel _ _ _ writes addr (frame addr inside))

theorem launch_dag_forward {commands : Nat → Command} {a b : Nat}
    (ordered : StreamEventOrdered commands a b) : a < b := by
  induction ordered with
  | sameStream submitted _ | event submitted _ _ => exact submitted
  | trans _ _ ih1 ih2 => exact Nat.lt_trans ih1 ih2

/-- A path between different streams must actually cross a record/wait
edge, even when its endpoints have other commands between them. -/
theorem cross_stream_needs_event {commands : Nat → Command} {a b : Nat}
    (ordered : StreamEventOrdered commands a b)
    (different : (commands a).stream ≠ (commands b).stream) :
    ∃ record wait src dst generation, a ≤ record ∧ record < wait ∧ wait ≤ b ∧
      src ≠ dst ∧ commands record = .recordEvent src generation ∧
      commands wait = .waitEvent dst generation := by
  induction ordered with
  | sameStream _ same => exact False.elim (different same)
  | @event record wait src dst generation submitted recorded waited =>
    rw [recorded, waited] at different
    exact ⟨record, wait, src, dst, generation, Nat.le_refl _, submitted, Nat.le_refl _,
      different, recorded, waited⟩
  | @trans a b c ab bc ihAB ihBC =>
    by_cases same : (commands a).stream = (commands b).stream
    · obtain ⟨r, w, s, t, g, br, rBeforeW, wc, st, hr, hw⟩ :=
        ihBC (fun h => different (same.trans h))
      exact ⟨r, w, s, t, g, Nat.le_trans (Nat.le_of_lt (launch_dag_forward ab)) br, rBeforeW, wc,
        st, hr, hw⟩
    · obtain ⟨r, w, s, t, g, ar, rBeforeW, wb, st, hr, hw⟩ := ihAB same
      exact ⟨r, w, s, t, g, ar, rBeforeW, Nat.le_trans wb (Nat.le_of_lt (launch_dag_forward bc)),
        st, hr, hw⟩

theorem schedule_respects_order {commands : Nat → Command} {a b : Nat}
    (schedule : Schedule commands) (ordered : StreamEventOrdered commands a b) :
    schedule.finish a < schedule.start b := by
  induction ordered with
  | sameStream submitted same => exact schedule.fifo submitted same
  | event submitted recorded waited => exact schedule.event submitted recorded waited
  | @trans a b c _ _ ih1 ih2 =>
    exact Nat.lt_trans (Nat.lt_of_lt_of_le ih1 (schedule.duration b)) ih2

/-- The producer's postcondition establishes readiness. Subsequent
workspace writes are framed off its live output, and the consumer's
precondition depends only on that output. -/
theorem composed_pipeline_sound {commands : Nat → Command} {producer consumer : Nat}
    {live : Span} {produced atConsumer : Memory}
    (schedule : Schedule commands) (ordered : StreamEventOrdered commands producer consumer)
    (steps : FramedSteps live produced atConsumer) (ready : Memory → Prop)
    (producerPost : ready produced)
    (readsLive : ∀ m n : Memory, (∀ addr, live.contains addr → m addr = n addr) →
      ready m → ready n) :
    schedule.finish producer < schedule.start consumer ∧
      (∀ addr, live.contains addr → atConsumer addr = produced addr) ∧ ready atConsumer := by
  have kept := framed_steps_preserve steps
  exact ⟨schedule_respects_order schedule ordered, kept,
    readsLive produced atConsumer (fun addr inside => (kept addr inside).symm) producerPost⟩

/-- Values use a common positive scale; L is a nonnegative integer.
Rational Lipschitz constants can be handled by clearing denominators. -/
theorem lipschitz_error_compose (gHat fyHat fy : Int) (L e_prod e_cons : Nat)
    (producer : (fyHat - fy).natAbs ≤ L * e_prod)
    (consumer : (gHat - fyHat).natAbs ≤ e_cons) :
    (gHat - fy).natAbs ≤ e_cons + L * e_prod := by
  have h : gHat - fy = (gHat - fyHat) + (fyHat - fy) := by omega
  rw [h]
  exact Nat.le_trans (Int.natAbs_add_le ..) (Nat.add_le_add consumer producer)

end HaloCerts.PipelineCompose

end
