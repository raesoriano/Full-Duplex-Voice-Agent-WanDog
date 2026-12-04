#!/usr/bin/env bash
# Run the offline suite and print one line per file.
#
# The repo's suites come in two shapes and this runner used to treat them as
# one, which made it report 14/14 PASS while six of those files ran no
# assertions at all:
#
#   * ENTRY-POINT scripts (test_ingest.py, test_verify.py, test_retrieval.py,
#     test_guard.py, test_tool_parity.py, ...) define test_* functions and a
#     main() that calls them, then raise SystemExit. Running the file works.
#
#   * PYTEST-STYLE modules (test_eventbus.py, test_clock.py,
#     test_turn_context.py) have no main() and no __main__ block. Running the
#     file exits 0 having done NOTHING -- a green tick for a suite that never
#     ran. test_tool_parity.py and test_tool_result.py were in that group.
#
# So: a file with no entry point is run through pytest, and any file that exits
# 0 while printing nothing is a FAILURE. "Passed" and "did not run" are
# different answers.
set -u
cd "$(dirname "$0")"
PY=./.venv/bin/python

FILES="${*:-test_step0.py test_ingest.py test_retrieval.py test_remote.py test_verify.py test_mode_filter.py test_eventbus.py test_clock.py test_turn_context.py test_guard.py test_results_cap.py test_tool_result.py test_tool_parity.py test_tool_secrets.py test_upload_fix.py test_image_pdf_pptx.py test_captions.py test_vision_outline_approval.py test_pptx_notes_cap.py test_tools_visible.py test_locator_anchor.py test_phase0_dedupe.py test_phase123.py test_phase4_graph.py test_phase4_images.py test_refusal_not_invention.py test_caps.py test_xlformula.py test_session_persistence.py test_session_pipeline.py}"

has_entry_point() {
  grep -q '__main__' "$1" 2>/dev/null
}

pass=0; fail=0; skip=0; failed=""

for f in $FILES; do
  [ -f "$f" ] || continue

  if has_entry_point "$f"; then
    out=$(timeout 280 "$PY" "$f" 2>&1)
    rc=$?
    # An entry-point script that prints nothing did not run.
    if [ $rc -eq 0 ] && [ -z "$(printf '%s' "$out" | tr -d '[:space:]')" ]; then
      printf "  FAIL  %s  (exit 0 but no output -- entry point did not run)\n" "$f"
      fail=$((fail+1)); failed="$failed $f"; continue
    fi
  else
    # No entry point: let pytest collect and call its test_* functions.
    out=$(timeout 280 "$PY" -m pytest -p no:cacheprovider -q "$f" 2>&1)
    rc=$?
    if printf '%s' "$out" | grep -q "no tests ran"; then
      printf "  SKIP  %s  (no tests collected)\n" "$f"
      skip=$((skip+1)); continue
    fi
  fi

  if [ $rc -eq 0 ]; then
    printf "  PASS  %s\n" "$f"; pass=$((pass+1))
  else
    printf "  FAIL  %s  (rc=%d)\n" "$f" "$rc"; fail=$((fail+1))
    failed="$failed $f"
  fi
done

echo
echo "passed: $pass   failed: $fail   skipped: $skip"
[ -n "$failed" ] && echo "failed:$failed"
exit $fail
