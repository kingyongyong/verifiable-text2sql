#!/bin/bash
# ============================================================
# AutoDL 环境配置 (setup_autodl.sh)  —— 针对实机重写
#
# 实机: RTX 5090 32GB (Blackwell sm_120) / 驱动 595 / CUDA 13.2
#       PyTorch 2.8.0 / Python 3.12 / 系统盘 30G / 数据盘 /root/autodl-tmp
#
# 关键决策:
#   · 32GB 显存 → 7B 用 bf16 LoRA，不装 bitsandbytes
#     (Blackwell 上 bitsandbytes 是最容易出兼容问题的包，能不装就不装)
#   · vLLM 装不上不阻塞 → run_inference.py 有 --backend hf 兜底
#
# 用法: bash setup_autodl.sh
# ============================================================
set -u   # 未定义变量报错，但不用 set -e（vLLM 失败要继续）

BLUE='\033[1;34m'; GREEN='\033[1;32m'; RED='\033[1;31m'; NC='\033[0m'
step() { echo -e "\n${BLUE}━━━ $1 ━━━${NC}"; }
ok()   { echo -e "${GREEN}✓ $1${NC}"; }
warn() { echo -e "${RED}⚠ $1${NC}"; }

step "1/6 磁盘检查与目录规划"
echo "数据盘容量:"
df -h /root/autodl-tmp
AVAIL=$(df -BG /root/autodl-tmp | tail -1 | awk '{print $4}' | tr -d 'G')
echo "可用: ${AVAIL}G"
if [ "$AVAIL" -lt 35 ]; then
    warn "数据盘可用不足 35G。模型 15G + BIRD dev 数据约 5G + 余量，可能不够。"
    warn "建议在 AutoDL 控制台扩容数据盘后再继续。"
fi
mkdir -p /root/autodl-tmp/{models,data,proj,out,cache}
ok "目录已建"

step "2/6 缓存重定向到数据盘（防止 30G 系统盘被撑爆）"
grep -q "PIP_CACHE_DIR" ~/.bashrc || cat >> ~/.bashrc <<'EOF'

# ---- Text2SQL 项目环境变量 ----
export PIP_CACHE_DIR=/root/autodl-tmp/cache/pip
export HF_HOME=/root/autodl-tmp/cache/hf
export MODELSCOPE_CACHE=/root/autodl-tmp/cache/modelscope
export PROJ=/root/autodl-tmp/proj
export DATA=/root/autodl-tmp/data
export MODELS=/root/autodl-tmp/models
export OUT=/root/autodl-tmp/out
EOF
export PIP_CACHE_DIR=/root/autodl-tmp/cache/pip
export HF_HOME=/root/autodl-tmp/cache/hf
export MODELSCOPE_CACHE=/root/autodl-tmp/cache/modelscope
mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$MODELSCOPE_CACHE"
ok "缓存已指向数据盘"

step "3/6 GPU 与 PyTorch 体检（装任何东西之前）"
python - <<'PY'
import sys, torch
print(f"Python  : {sys.version.split()[0]}")
print(f"PyTorch : {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(0)
    print(f"GPU     : {torch.cuda.get_device_name(0)}")
    print(f"算力    : sm_{cap[0]}{cap[1]}   (5090 应为 sm_120)")
    print(f"显存    : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    # 实际算一次 bf16，确认 Blackwell 内核可用
    x = torch.randn(2048, 2048, device='cuda', dtype=torch.bfloat16)
    y = (x @ x).float().sum().item()
    print(f"bf16实测: {'通过' if y == y else '失败'}")
else:
    print("!! CUDA 不可用，停止，先解决驱动问题")
    sys.exit(1)
PY
[ $? -ne 0 ] && { warn "GPU 体检未通过，中止"; exit 1; }
ok "GPU 正常"

step "4/6 安装依赖"
PIP="pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple"

echo "→ 基础工具"
$PIP sqlglot modelscope && ok "sqlglot / modelscope"

echo "→ 训练相关（不装 bitsandbytes：32G 显存跑 bf16 LoRA 足够，避开 Blackwell 兼容坑）"
$PIP peft transformers accelerate datasets && ok "peft / transformers / accelerate"

echo "→ vLLM（可能失败，失败不阻塞）"
if pip install -q vllm 2>/dev/null; then
    ok "vLLM 安装成功"
else
    warn "vLLM 常规安装失败，尝试 nightly（Blackwell 支持较新）"
    pip install -q vllm --pre --extra-index-url https://wheels.vllm.ai/nightly \
        && ok "vLLM nightly 成功" \
        || warn "vLLM 不可用 → 推理时加 --backend hf（慢 5-10 倍但结果一致）"
fi

step "5/6 安装后复检（关键：vLLM 可能降级 PyTorch）"
python - <<'PY'
import torch
print(f"PyTorch : {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print("!! PyTorch 被降级导致 CUDA 失效，执行下面这条恢复：")
    print("   pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128")
try:
    import vllm
    print(f"vLLM    : {vllm.__version__}  → 推理用 --backend vllm")
except Exception as e:
    print(f"vLLM    : 不可用({str(e)[:50]})  → 推理用 --backend hf")
import sqlglot, transformers, peft
print(f"sqlglot : {sqlglot.__version__}")
print(f"transformers: {transformers.__version__}")
print(f"peft    : {peft.__version__}")
PY

step "6/6 锁版本 + 清缓存"
pip freeze 2>/dev/null | grep -Ei "^(torch|vllm|transformers|peft|sqlglot|accelerate|datasets)==" \
  > /root/autodl-tmp/proj/requirements.lock
echo "已锁定（写进论文的可复现信息）:"
cat /root/autodl-tmp/proj/requirements.lock
pip cache purge >/dev/null 2>&1
echo -e "\n磁盘占用:"
df -h / /root/autodl-tmp

echo -e "\n${GREEN}════════ 环境配置完成 ════════${NC}"
echo "目录约定（已写入 ~/.bashrc，新开终端自动生效）:"
echo "  \$PROJ   = /root/autodl-tmp/proj    代码"
echo "  \$DATA   = /root/autodl-tmp/data    数据集"
echo "  \$MODELS = /root/autodl-tmp/models  模型"
echo "  \$OUT    = /root/autodl-tmp/out     产出"
echo ""
echo "下一步: source ~/.bashrc  然后下载模型"
