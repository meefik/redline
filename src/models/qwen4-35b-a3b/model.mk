# Qwen4-35B-A3B: host sources, kernels in models/qwen4-35b-a3b/kernels, test/ngram_check.c for the
# n-gram table's host code. `redline` serves with chat_encode (models/qwen4-35b-a3b/chat.c: the prompt as ids).
SRC := engine/image.c engine/session.c engine/prefill.c engine/spec.c engine/batch.c engine/api.c engine/tier.c engine/red.c engine/tok.c engine/dev.c layers/lin.c layers/tq.c layers/rowpick.c layers/gdn.c layers/attn.c layers/stats.c models/qwen4-35b-a3b/ops.c models/qwen4-35b-a3b/ple.c layers/drafter.c engine/drafter_bind.c engine/weights.c engine/sample.c models/qwen4-35b-a3b/run.c engine/json.c models/qwen4-35b-a3b/chat.c engine/serve.c engine/run_base.c engine/ckpt.c engine/kvpool.c engine/http.c layers/vit.c layers/vit_qwen.c
LAYER_KERNELS := attn_prefill attn_verify conv_state decode drafter gdn_conv gdn_cumsum gdn_kkt gdn_scan gdn_spec kv_store lin mm_i8 qk_cache rope_table rotq rowpick stats tq_dequant tq_embed tq_gemv vit   # the shared kernels (layers/kernels) this model links
LAYER_TESTS := rowpick_check drafter_ops_check vit_qwen_check vit_qwen_run_check   # layers/test/*.c checked in this model's build
OWN_TESTS := ngram_check   # built below, without the engine
RUN_OWN_TESTS := serve_check serve_clients_check serve_sessions_check serve_concurrent_check   # models/qwen4-35b-a3b/test/*.c that run the built executable: no engine link

# the n-gram table's host code needs no kernels: its own small build
$(OUT)/ngram_check: models/qwen4-35b-a3b/test/ngram_check.c models/qwen4-35b-a3b/ple.c models/qwen4-35b-a3b/ple.h
	@mkdir -p $(OUT)
	$(CC) $(CFLAGS) $(INC) -o $@ models/qwen4-35b-a3b/test/ngram_check.c models/qwen4-35b-a3b/ple.c $(LDFLAGS) -lpthread
