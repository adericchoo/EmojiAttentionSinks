set -u
PY="/c/Users/aderi/anaconda3/envs/eas/python.exe"
ROOT="/c/Users/aderi/Development/EmojiAttentionSinks"
cd "$ROOT"
declare -A SCRIPTS=(
  [02_run_validation]=validation
  [04_meaning_matched_control]=control_meaning_matched
  [05_fragment_breakdown]=fragment_breakdown
  [06_byte_structure]=leg3_byte_structure
  [07_narrow_sink]=leg3b_narrow_sink
  [08_value_state_drain]=leg3c_value_state_drain
  [09_attention_theft]=leg4_attention_theft
  [10_causal_ablation]=leg5_causal_ablation
  [11_who_attends]=leg11_who_attends
)
ORDER="02_run_validation 04_meaning_matched_control 05_fragment_breakdown 06_byte_structure 07_narrow_sink 08_value_state_drain 09_attention_theft 10_causal_ablation 11_who_attends"
declare -A MODELS=( [primary]=pythia410m [replication]=qwen25_05b )
for s in $ORDER; do
  label=${SCRIPTS[$s]}
  for key in primary replication; do
    mlabel=${MODELS[$key]}
    out="outputs/logs/${label}_${mlabel}.txt"
    echo ">>> RUN $s [$key/$mlabel] -> $out"
    "$PY" "scripts/${s}.py" "$key" > "$out" 2>&1
    echo "    exit=$? $(wc -l < "$out") lines"
  done
done
echo "ALL DONE"
