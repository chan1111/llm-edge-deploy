#!/bin/bash
cd /work/executorch
export QNN_SDK_ROOT=/work/qnn/qairt/2.51.0.260929
export LD_LIBRARY_PATH=$QNN_SDK_ROOT/lib/x86_64-linux-clang:$LD_LIBRARY_PATH
export PYTHONPATH=/work/executorch/build-x86:$PYTHONPATH
mkdir -p /work/qnn_out
run_qnn(){
  name=$1; shift
  /usr/bin/time -v /work/venvB2/bin/python examples/qualcomm/oss_scripts/llama/llama.py \
    --soc_model SM8750 --model_mode hybrid --max_seq_len 2048 --max_context_len 2048 \
    --prefill_ar_len 128 --compile_only --build_folder build-x86 --prompt "Hello" \
    --calib_tasks wikitext --calib_limit 1 \
    --artifact /work/qnn_out/$name "$@" > /work/logs/qnn-$name.log 2>&1
  echo "QNN $name rc=$?"
  ls -lh /work/qnn_out/$name/ 2>/dev/null | head -20
}
run_qnn qwen3-0_6b-default --decoder_model qwen3-0_6b
echo QNN_RUN_DONE
