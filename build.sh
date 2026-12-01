#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

JOBS="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)"
echo "using $JOBS cores"

# resolve one explicit venv Python interpreter for both Nuitka and torch_shm_manager
if [[ -n "${PYTHON_BIN:-}" ]]; then
  VENV_PYTHON="$PYTHON_BIN"
elif [[ -x "$SCRIPT_DIR/.venv-linux/bin/python" ]]; then
  VENV_PYTHON="$SCRIPT_DIR/.venv-linux/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
  VENV_PYTHON="$VIRTUAL_ENV/bin/python"
else
  echo "error: expected Python interpreter at $SCRIPT_DIR/.venv-linux/bin/python (or set PYTHON_BIN / activate a virtualenv)" >&2
  exit 1
fi

if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "error: Python interpreter is not executable: $VENV_PYTHON" >&2
  exit 1
fi

echo "using Python: $VENV_PYTHON ($("$VENV_PYTHON" --version))"
NUITKA_VERSION_OUTPUT="$("$VENV_PYTHON" -m nuitka --version)"
NUITKA_VERSION="${NUITKA_VERSION_OUTPUT%%$'\n'*}"
echo "using Nuitka: $NUITKA_VERSION"

# Nuitka 4.x flags patchelf 0.10 and 0.11 because they can break Qt plugins
if command -v patchelf >/dev/null 2>&1; then
  PATCHELF_VERSION_OUTPUT="$(patchelf --version 2>&1)"
  PATCHELF_VERSION="${PATCHELF_VERSION_OUTPUT%%$'\n'*}"
  echo "using patchelf: $PATCHELF_VERSION"
  if [[ "$PATCHELF_VERSION" =~ (^|[^0-9])0\.(10|11)([^0-9]|$) ]]; then
    echo "error: unsupported patchelf version ($PATCHELF_VERSION); Nuitka 4.x requires patchelf != 0.10/0.11 (upgrade to >= 0.12)" >&2
    exit 1
  fi
else
  echo "note: patchelf not found in PATH; Nuitka may require or download a compatible version"
fi

# check for required files before building
echo "checking for torch_shm_manager..."
TORCH_SHM_MANAGER="$("$VENV_PYTHON" -c 'import pathlib, torch; p = pathlib.Path(torch.__file__).resolve().parent / "bin" / "torch_shm_manager"; print(p if p.is_file() else "")')"
if [[ -z "$TORCH_SHM_MANAGER" || ! -f "$TORCH_SHM_MANAGER" ]]; then
  echo "error: torch_shm_manager not found for $VENV_PYTHON" >&2
  exit 1
fi
if [[ ! -x "$TORCH_SHM_MANAGER" ]]; then
  echo "error: torch_shm_manager is not executable: $TORCH_SHM_MANAGER" >&2
  exit 1
fi

echo "Found torch_shm_manager at: $TORCH_SHM_MANAGER"

REQUIRED_RESOURCES=(
  "resources/branding/textum-T-icon.png"
  "resources/sfx/mixkit-positive-notification-951.wav"
  "resources/words/ws_DE.txt"
  "resources/words/ws_EN.txt"
  "resources/words/ws_NL.txt"
)
for rel_path in "${REQUIRED_RESOURCES[@]}"; do
  if [[ ! -f "$SCRIPT_DIR/$rel_path" ]]; then
    echo "error: required resource missing before build: $rel_path" >&2
    exit 1
  fi
done

MODEL_DIRS=("kosmos-2.5" "trocr" "yolo" "churro3b")
PRESENT_MODEL_DIRS=()
for model_dir in "${MODEL_DIRS[@]}"; do
  if [[ -d "$SCRIPT_DIR/resources/models/$model_dir" ]] && [[ -n "$(ls -A "$SCRIPT_DIR/resources/models/$model_dir")" ]]; then
    PRESENT_MODEL_DIRS+=("$model_dir")
  else
    echo "warning: model directory missing or empty before build: resources/models/$model_dir" >&2
  fi
done

DIST_DIR="$SCRIPT_DIR/dist"
mkdir -p "$DIST_DIR"
STAGE_DIR="$(mktemp -d "$DIST_DIR/.build-linux.XXXXXX")"
cleanup() {
  if [[ -n "${STAGE_DIR:-}" && -d "$STAGE_DIR" ]]; then
    rm -rf "$STAGE_DIR"
  fi
}
trap cleanup EXIT

time "$VENV_PYTHON" -m nuitka textum.py \
  --jobs="$JOBS" \
  --mode=standalone \
  --linux-icon='resources/branding/textum-T-icon.png' \
  --company-name=Textum \
  --product-name=Textum \
  --file-version=0.1.0 \
  --product-version=0.1.0 \
  --enable-plugin=pyside6 \
  --output-dir="$STAGE_DIR" \
  --include-package=transformers.models.kosmos2_5 \
  --include-package=transformers.models.trocr  \
  --include-package=transformers.models.qwen2 \
  --include-package=transformers.models.qwen2_vl \
  --include-package=transformers.models.qwen2_5_vl \
  --include-module=PIL.Image \
  --include-package-data=ultralytics \
  --include-package-data=certifi \
  --include-distribution-metadata=pillow \
  --include-distribution-metadata=matplotlib \
  --include-data-dir=./resources/branding=./resources/branding \
  --include-data-dir=./resources/fonts=./resources/fonts \
  --include-data-dir=./resources/sfx=./resources/sfx \
  --include-data-dir=./resources/words=./resources/words \
  --include-data-files=./resources/check.txt=./resources/check.txt \
  --assume-yes-for-downloads \
  --report=nuitka-report.xml \
  --verbose-output=nuitka-verbose.txt \
  --module-parameter=torch-disable-jit=yes \
  --include-data-files="${TORCH_SHM_MANAGER}=torch/bin/torch_shm_manager" \
  --nofollow-import-to=colorthief \
  --nofollow-import-to=diffusers \
  --nofollow-import-to=distutils \
  --nofollow-import-to=evaluate \
  --nofollow-import-to=fitz.annot \
  --nofollow-import-to=fitz.font \
  --nofollow-import-to=fitz.geometry \
  --nofollow-import-to=fitz.link \
  --nofollow-import-to=fitz.outline \
  --nofollow-import-to=fitz.story \
  --nofollow-import-to=fitz.table \
  --nofollow-import-to=fitz.textpage \
  --nofollow-import-to=fitz.textsearch \
  --nofollow-import-to=fitz.tools \
  --nofollow-import-to=fitz.utils \
  --nofollow-import-to=fitz.widget \
  --nofollow-import-to=fitz.xml2text \
  --nofollow-import-to=hf_xet \
  --nofollow-import-to=huggingface_hub.inference \
  --nofollow-import-to=huggingface_hub.tools \
  --nofollow-import-to=IPython \
  --nofollow-import-to=IPython.* \
  --nofollow-import-to=jupyter \
  --nofollow-import-to=jupyter.* \
  --nofollow-import-to=nbformat \
  --nofollow-import-to=notebook \
  --nofollow-import-to=numpy.distutils \
  --nofollow-import-to=numpy.matlib \
  --nofollow-import-to=pkg_resources \
  --nofollow-import-to=pymupdf.font \
  --nofollow-import-to=PySide6.Qt3DCore \
  --nofollow-import-to=PySide6.QtBluetooth \
  --nofollow-import-to=PySide6.QtCharts \
  --nofollow-import-to=PySide6.QtDataVisualization \
  --nofollow-import-to=PySide6.QtLocation \
  --nofollow-import-to=PySide6.QtPositioning \
  --nofollow-import-to=PySide6.QtQml \
  --nofollow-import-to=PySide6.QtQuick \
  --nofollow-import-to=PySide6.QtSensors \
  --nofollow-import-to=PySide6.QtSql \
  --nofollow-import-to=PySide6.QtWebEngine \
  --nofollow-import-to=PySide6.QtWebEngineWidgets \
  --nofollow-import-to=setuptools \
  --nofollow-import-to=torch.utils.benchmark \
  --nofollow-import-to=torch.utils.cpp_extension \
  --nofollow-import-to=torch.utils.mobile_optimizer \
  --nofollow-import-to=torch.utils.tensorboard \
  --nofollow-import-to=torchvision \
  --nofollow-import-to=tqdm.notebook \
  --nofollow-import-to=transformers.agents \
  --nofollow-import-to=transformers.benchmark \
  --nofollow-import-to=transformers.benchmark.benchmark \
  --nofollow-import-to=transformers.benchmark.benchmark_args \
  --nofollow-import-to=transformers.benchmark.benchmark_utils \
  --nofollow-import-to=transformers.commands \
  --nofollow-import-to=transformers.convert_graph_to_onnx \
  --nofollow-import-to=transformers.convert_pytorch_checkpoint_to_tf2 \
  --nofollow-import-to=transformers.data \
  --nofollow-import-to=transformers.debug_utils \
  --nofollow-import-to=transformers.models.afmoe \
  --nofollow-import-to=transformers.models.aimv2 \
  --nofollow-import-to=transformers.models.albert \
  --nofollow-import-to=transformers.models.align \
  --nofollow-import-to=transformers.models.altclip \
  --nofollow-import-to=transformers.models.apertus \
  --nofollow-import-to=transformers.models.arcee \
  --nofollow-import-to=transformers.models.aria \
  --nofollow-import-to=transformers.models.audio_spectrogram_transformer \
  --nofollow-import-to=transformers.models.audioflamingo3 \
  --nofollow-import-to=transformers.models.autoformer \
  --nofollow-import-to=transformers.models.aya_vision \
  --nofollow-import-to=transformers.models.bamba \
  --nofollow-import-to=transformers.models.bark \
  --nofollow-import-to=transformers.models.bart \
  --nofollow-import-to=transformers.models.barthez \
  --nofollow-import-to=transformers.models.bartpho \
  --nofollow-import-to=transformers.models.beit \
  --nofollow-import-to=transformers.models.bert \
  --nofollow-import-to=transformers.models.bert_generation \
  --nofollow-import-to=transformers.models.bert_japanese \
  --nofollow-import-to=transformers.models.bertweet \
  --nofollow-import-to=transformers.models.big_bird \
  --nofollow-import-to=transformers.models.bigbird_pegasus \
  --nofollow-import-to=transformers.models.biogpt \
  --nofollow-import-to=transformers.models.bit \
  --nofollow-import-to=transformers.models.bitnet \
  --nofollow-import-to=transformers.models.blenderbot \
  --nofollow-import-to=transformers.models.blenderbot_small \
  --nofollow-import-to=transformers.models.blip \
  --nofollow-import-to=transformers.models.blip_2 \
  --nofollow-import-to=transformers.models.bloom \
  --nofollow-import-to=transformers.models.blt \
  --nofollow-import-to=transformers.models.bridgetower \
  --nofollow-import-to=transformers.models.bros \
  --nofollow-import-to=transformers.models.byt5 \
  --nofollow-import-to=transformers.models.camembert \
  --nofollow-import-to=transformers.models.canine \
  --nofollow-import-to=transformers.models.chameleon \
  --nofollow-import-to=transformers.models.chinese_clip \
  --nofollow-import-to=transformers.models.chmv2 \
  --nofollow-import-to=transformers.models.clap \
  --nofollow-import-to=transformers.models.clip \
  --nofollow-import-to=transformers.models.clipseg \
  --nofollow-import-to=transformers.models.clvp \
  --nofollow-import-to=transformers.models.code_llama \
  --nofollow-import-to=transformers.models.codegen \
  --nofollow-import-to=transformers.models.cohere \
  --nofollow-import-to=transformers.models.cohere2 \
  --nofollow-import-to=transformers.models.cohere2_moe \
  --nofollow-import-to=transformers.models.cohere2_vision \
  --nofollow-import-to=transformers.models.cohere_asr \
  --nofollow-import-to=transformers.models.colmodernvbert \
  --nofollow-import-to=transformers.models.colpali \
  --nofollow-import-to=transformers.models.colqwen2 \
  --nofollow-import-to=transformers.models.conditional_detr \
  --nofollow-import-to=transformers.models.convbert \
  --nofollow-import-to=transformers.models.convnext \
  --nofollow-import-to=transformers.models.convnextv2 \
  --nofollow-import-to=transformers.models.cpm \
  --nofollow-import-to=transformers.models.cpmant \
  --nofollow-import-to=transformers.models.csm \
  --nofollow-import-to=transformers.models.ctrl \
  --nofollow-import-to=transformers.models.cvt \
  --nofollow-import-to=transformers.models.cwm \
  --nofollow-import-to=transformers.models.d_fine \
  --nofollow-import-to=transformers.models.dab_detr \
  --nofollow-import-to=transformers.models.dac \
  --nofollow-import-to=transformers.models.data2vec \
  --nofollow-import-to=transformers.models.dbrx \
  --nofollow-import-to=transformers.models.deberta \
  --nofollow-import-to=transformers.models.deberta_v2 \
  --nofollow-import-to=transformers.models.decision_transformer \
  --nofollow-import-to=transformers.models.deepseek_ocr2 \
  --nofollow-import-to=transformers.models.deepseek_v2 \
  --nofollow-import-to=transformers.models.deepseek_v3 \
  --nofollow-import-to=transformers.models.deepseek_v4 \
  --nofollow-import-to=transformers.models.deepseek_vl \
  --nofollow-import-to=transformers.models.deepseek_vl_hybrid \
  --nofollow-import-to=transformers.models.deformable_detr \
  --nofollow-import-to=transformers.models.deimv2 \
  --nofollow-import-to=transformers.models.deit \
  --nofollow-import-to=transformers.models.depth_anything \
  --nofollow-import-to=transformers.models.depth_pro \
  --nofollow-import-to=transformers.models.detr \
  --nofollow-import-to=transformers.models.dia \
  --nofollow-import-to=transformers.models.dialogpt \
  --nofollow-import-to=transformers.models.diffllama \
  --nofollow-import-to=transformers.models.dinat \
  --nofollow-import-to=transformers.models.dinov2 \
  --nofollow-import-to=transformers.models.dinov2_with_registers \
  --nofollow-import-to=transformers.models.dinov3_convnext \
  --nofollow-import-to=transformers.models.dinov3_vit \
  --nofollow-import-to=transformers.models.distilbert \
  --nofollow-import-to=transformers.models.dit \
  --nofollow-import-to=transformers.models.doge \
  --nofollow-import-to=transformers.models.donut \
  --nofollow-import-to=transformers.models.dots1 \
  --nofollow-import-to=transformers.models.dpr \
  --nofollow-import-to=transformers.models.dpt \
  --nofollow-import-to=transformers.models.edgetam \
  --nofollow-import-to=transformers.models.edgetam_video \
  --nofollow-import-to=transformers.models.efficientloftr \
  --nofollow-import-to=transformers.models.efficientnet \
  --nofollow-import-to=transformers.models.electra \
  --nofollow-import-to=transformers.models.emu3 \
  --nofollow-import-to=transformers.models.encodec \
  --nofollow-import-to=transformers.models.eomt \
  --nofollow-import-to=transformers.models.eomt_dinov3 \
  --nofollow-import-to=transformers.models.ernie \
  --nofollow-import-to=transformers.models.ernie4_5 \
  --nofollow-import-to=transformers.models.ernie4_5_moe \
  --nofollow-import-to=transformers.models.ernie4_5_vl_moe \
  --nofollow-import-to=transformers.models.esm \
  --nofollow-import-to=transformers.models.eurobert \
  --nofollow-import-to=transformers.models.evolla \
  --nofollow-import-to=transformers.models.exaone4 \
  --nofollow-import-to=transformers.models.exaone4_5 \
  --nofollow-import-to=transformers.models.exaone_moe \
  --nofollow-import-to=transformers.models.falcon \
  --nofollow-import-to=transformers.models.falcon_h1 \
  --nofollow-import-to=transformers.models.falcon_mamba \
  --nofollow-import-to=transformers.models.fast_vlm \
  --nofollow-import-to=transformers.models.fastspeech2_conformer \
  --nofollow-import-to=transformers.models.flaubert \
  --nofollow-import-to=transformers.models.flava \
  --nofollow-import-to=transformers.models.flex_olmo \
  --nofollow-import-to=transformers.models.florence2 \
  --nofollow-import-to=transformers.models.fnet \
  --nofollow-import-to=transformers.models.focalnet \
  --nofollow-import-to=transformers.models.fsmt \
  --nofollow-import-to=transformers.models.funnel \
  --nofollow-import-to=transformers.models.fuyu \
  --nofollow-import-to=transformers.models.gemma \
  --nofollow-import-to=transformers.models.gemma2 \
  --nofollow-import-to=transformers.models.gemma3 \
  --nofollow-import-to=transformers.models.gemma3n \
  --nofollow-import-to=transformers.models.gemma4 \
  --nofollow-import-to=transformers.models.gemma4_assistant \
  --nofollow-import-to=transformers.models.gemma4_unified \
  --nofollow-import-to=transformers.models.gemma4_unified_assistant \
  --nofollow-import-to=transformers.models.git \
  --nofollow-import-to=transformers.models.glm \
  --nofollow-import-to=transformers.models.glm4 \
  --nofollow-import-to=transformers.models.glm46v \
  --nofollow-import-to=transformers.models.glm4_moe \
  --nofollow-import-to=transformers.models.glm4_moe_lite \
  --nofollow-import-to=transformers.models.glm4v \
  --nofollow-import-to=transformers.models.glm4v_moe \
  --nofollow-import-to=transformers.models.glm_image \
  --nofollow-import-to=transformers.models.glm_moe_dsa \
  --nofollow-import-to=transformers.models.glm_ocr \
  --nofollow-import-to=transformers.models.glmasr \
  --nofollow-import-to=transformers.models.glmga \
  --nofollow-import-to=transformers.models.glpn \
  --nofollow-import-to=transformers.models.got_ocr2 \
  --nofollow-import-to=transformers.models.gpt2 \
  --nofollow-import-to=transformers.models.gpt_bigcode \
  --nofollow-import-to=transformers.models.gpt_neo \
  --nofollow-import-to=transformers.models.gpt_neox \
  --nofollow-import-to=transformers.models.gpt_neox_japanese \
  --nofollow-import-to=transformers.models.gpt_oss \
  --nofollow-import-to=transformers.models.gpt_sw3 \
  --nofollow-import-to=transformers.models.gptj \
  --nofollow-import-to=transformers.models.granite \
  --nofollow-import-to=transformers.models.granite4_vision \
  --nofollow-import-to=transformers.models.granite_speech \
  --nofollow-import-to=transformers.models.granite_speech_plus \
  --nofollow-import-to=transformers.models.granitemoe \
  --nofollow-import-to=transformers.models.granitemoehybrid \
  --nofollow-import-to=transformers.models.granitemoeshared \
  --nofollow-import-to=transformers.models.grounding_dino \
  --nofollow-import-to=transformers.models.groupvit \
  --nofollow-import-to=transformers.models.helium \
  --nofollow-import-to=transformers.models.herbert \
  --nofollow-import-to=transformers.models.hgnet_v2 \
  --nofollow-import-to=transformers.models.hiera \
  --nofollow-import-to=transformers.models.higgs_audio_v2 \
  --nofollow-import-to=transformers.models.higgs_audio_v2_tokenizer \
  --nofollow-import-to=transformers.models.hrm_text \
  --nofollow-import-to=transformers.models.hubert \
  --nofollow-import-to=transformers.models.hunyuan_v1_dense \
  --nofollow-import-to=transformers.models.hunyuan_v1_moe \
  --nofollow-import-to=transformers.models.hy_v3 \
  --nofollow-import-to=transformers.models.hyperclovax \
  --nofollow-import-to=transformers.models.ibert \
  --nofollow-import-to=transformers.models.idefics \
  --nofollow-import-to=transformers.models.idefics2 \
  --nofollow-import-to=transformers.models.idefics3 \
  --nofollow-import-to=transformers.models.ijepa \
  --nofollow-import-to=transformers.models.imagegpt \
  --nofollow-import-to=transformers.models.informer \
  --nofollow-import-to=transformers.models.instructblip \
  --nofollow-import-to=transformers.models.instructblipvideo \
  --nofollow-import-to=transformers.models.internvl \
  --nofollow-import-to=transformers.models.jais2 \
  --nofollow-import-to=transformers.models.jamba \
  --nofollow-import-to=transformers.models.janus \
  --nofollow-import-to=transformers.models.jetmoe \
  --nofollow-import-to=transformers.models.jina_embeddings_v3 \
  --nofollow-import-to=transformers.models.kosmos2 \
  --nofollow-import-to=transformers.models.kyutai_speech_to_text \
  --nofollow-import-to=transformers.models.laguna \
  --nofollow-import-to=transformers.models.lasr \
  --nofollow-import-to=transformers.models.layoutlm \
  --nofollow-import-to=transformers.models.layoutlmv2 \
  --nofollow-import-to=transformers.models.layoutlmv3 \
  --nofollow-import-to=transformers.models.layoutxlm \
  --nofollow-import-to=transformers.models.led \
  --nofollow-import-to=transformers.models.levit \
  --nofollow-import-to=transformers.models.lfm2 \
  --nofollow-import-to=transformers.models.lfm2_moe \
  --nofollow-import-to=transformers.models.lfm2_vl \
  --nofollow-import-to=transformers.models.lightglue \
  --nofollow-import-to=transformers.models.lighton_ocr \
  --nofollow-import-to=transformers.models.lilt \
  --nofollow-import-to=transformers.models.llama \
  --nofollow-import-to=transformers.models.llama4 \
  --nofollow-import-to=transformers.models.llava \
  --nofollow-import-to=transformers.models.llava_next \
  --nofollow-import-to=transformers.models.llava_next_video \
  --nofollow-import-to=transformers.models.llava_onevision \
  --nofollow-import-to=transformers.models.longcat_flash \
  --nofollow-import-to=transformers.models.longformer \
  --nofollow-import-to=transformers.models.longt5 \
  --nofollow-import-to=transformers.models.luke \
  --nofollow-import-to=transformers.models.lw_detr \
  --nofollow-import-to=transformers.models.lxmert \
  --nofollow-import-to=transformers.models.m2m_100 \
  --nofollow-import-to=transformers.models.mamba \
  --nofollow-import-to=transformers.models.mamba2 \
  --nofollow-import-to=transformers.models.marian \
  --nofollow-import-to=transformers.models.markuplm \
  --nofollow-import-to=transformers.models.mask2former \
  --nofollow-import-to=transformers.models.maskformer \
  --nofollow-import-to=transformers.models.mbart \
  --nofollow-import-to=transformers.models.mbart50 \
  --nofollow-import-to=transformers.models.megatron_bert \
  --nofollow-import-to=transformers.models.megatron_gpt2 \
  --nofollow-import-to=transformers.models.mellum \
  --nofollow-import-to=transformers.models.metaclip_2 \
  --nofollow-import-to=transformers.models.mgp_str \
  --nofollow-import-to=transformers.models.mimi \
  --nofollow-import-to=transformers.models.minicpmv4_6 \
  --nofollow-import-to=transformers.models.minimax \
  --nofollow-import-to=transformers.models.minimax_m2 \
  --nofollow-import-to=transformers.models.ministral \
  --nofollow-import-to=transformers.models.ministral3 \
  --nofollow-import-to=transformers.models.mistral \
  --nofollow-import-to=transformers.models.mistral3 \
  --nofollow-import-to=transformers.models.mistral4 \
  --nofollow-import-to=transformers.models.mixtral \
  --nofollow-import-to=transformers.models.mlcd \
  --nofollow-import-to=transformers.models.mllama \
  --nofollow-import-to=transformers.models.mluke \
  --nofollow-import-to=transformers.models.mm_grounding_dino \
  --nofollow-import-to=transformers.models.mobilebert \
  --nofollow-import-to=transformers.models.mobilenet_v1 \
  --nofollow-import-to=transformers.models.mobilenet_v2 \
  --nofollow-import-to=transformers.models.mobilevit \
  --nofollow-import-to=transformers.models.mobilevitv2 \
  --nofollow-import-to=transformers.models.modernbert \
  --nofollow-import-to=transformers.models.modernbert_decoder \
  --nofollow-import-to=transformers.models.modernvbert \
  --nofollow-import-to=transformers.models.moonshine \
  --nofollow-import-to=transformers.models.moonshine_streaming \
  --nofollow-import-to=transformers.models.moshi \
  --nofollow-import-to=transformers.models.mpnet \
  --nofollow-import-to=transformers.models.mpt \
  --nofollow-import-to=transformers.models.mra \
  --nofollow-import-to=transformers.models.mt5 \
  --nofollow-import-to=transformers.models.musicflamingo \
  --nofollow-import-to=transformers.models.musicgen \
  --nofollow-import-to=transformers.models.musicgen_melody \
  --nofollow-import-to=transformers.models.mvp \
  --nofollow-import-to=transformers.models.myt5 \
  --nofollow-import-to=transformers.models.nanochat \
  --nofollow-import-to=transformers.models.nemotron \
  --nofollow-import-to=transformers.models.nemotron_h \
  --nofollow-import-to=transformers.models.nllb \
  --nofollow-import-to=transformers.models.nllb_moe \
  --nofollow-import-to=transformers.models.nomic_bert \
  --nofollow-import-to=transformers.models.nougat \
  --nofollow-import-to=transformers.models.nystromformer \
  --nofollow-import-to=transformers.models.olmo \
  --nofollow-import-to=transformers.models.olmo2 \
  --nofollow-import-to=transformers.models.olmo3 \
  --nofollow-import-to=transformers.models.olmo_hybrid \
  --nofollow-import-to=transformers.models.olmoe \
  --nofollow-import-to=transformers.models.omdet_turbo \
  --nofollow-import-to=transformers.models.oneformer \
  --nofollow-import-to=transformers.models.openai \
  --nofollow-import-to=transformers.models.openai_privacy_filter \
  --nofollow-import-to=transformers.models.opt \
  --nofollow-import-to=transformers.models.ovis2 \
  --nofollow-import-to=transformers.models.owlv2 \
  --nofollow-import-to=transformers.models.owlvit \
  --nofollow-import-to=transformers.models.paddleocr_vl \
  --nofollow-import-to=transformers.models.paligemma \
  --nofollow-import-to=transformers.models.parakeet \
  --nofollow-import-to=transformers.models.patchtsmixer \
  --nofollow-import-to=transformers.models.patchtst \
  --nofollow-import-to=transformers.models.pe_audio \
  --nofollow-import-to=transformers.models.pe_audio_video \
  --nofollow-import-to=transformers.models.pe_video \
  --nofollow-import-to=transformers.models.pegasus \
  --nofollow-import-to=transformers.models.pegasus_x \
  --nofollow-import-to=transformers.models.perceiver \
  --nofollow-import-to=transformers.models.perception_lm \
  --nofollow-import-to=transformers.models.persimmon \
  --nofollow-import-to=transformers.models.phi \
  --nofollow-import-to=transformers.models.phi3 \
  --nofollow-import-to=transformers.models.phi4_multimodal \
  --nofollow-import-to=transformers.models.phimoe \
  --nofollow-import-to=transformers.models.phobert \
  --nofollow-import-to=transformers.models.pi0 \
  --nofollow-import-to=transformers.models.pix2struct \
  --nofollow-import-to=transformers.models.pixio \
  --nofollow-import-to=transformers.models.pixtral \
  --nofollow-import-to=transformers.models.plbart \
  --nofollow-import-to=transformers.models.poolformer \
  --nofollow-import-to=transformers.models.pop2piano \
  --nofollow-import-to=transformers.models.pp_chart2table \
  --nofollow-import-to=transformers.models.pp_doclayout_v2 \
  --nofollow-import-to=transformers.models.pp_doclayout_v3 \
  --nofollow-import-to=transformers.models.pp_formulanet \
  --nofollow-import-to=transformers.models.pp_lcnet \
  --nofollow-import-to=transformers.models.pp_lcnet_v3 \
  --nofollow-import-to=transformers.models.pp_lcnet_v4 \
  --nofollow-import-to=transformers.models.pp_ocrv5_mobile_det \
  --nofollow-import-to=transformers.models.pp_ocrv5_mobile_rec \
  --nofollow-import-to=transformers.models.pp_ocrv5_server_det \
  --nofollow-import-to=transformers.models.pp_ocrv5_server_rec \
  --nofollow-import-to=transformers.models.pp_ocrv6_medium_det \
  --nofollow-import-to=transformers.models.pp_ocrv6_small_det \
  --nofollow-import-to=transformers.models.pp_ocrv6_small_rec \
  --nofollow-import-to=transformers.models.pp_ocrv6_tiny_rec \
  --nofollow-import-to=transformers.models.prompt_depth_anything \
  --nofollow-import-to=transformers.models.prophetnet \
  --nofollow-import-to=transformers.models.pvt \
  --nofollow-import-to=transformers.models.pvt_v2 \
  --nofollow-import-to=transformers.models.qianfan_ocr \
  --nofollow-import-to=transformers.models.qwen2_5_omni \
  --nofollow-import-to=transformers.models.qwen2_audio \
  --nofollow-import-to=transformers.models.qwen2_moe \
  --nofollow-import-to=transformers.models.qwen3 \
  --nofollow-import-to=transformers.models.qwen3_5 \
  --nofollow-import-to=transformers.models.qwen3_5_moe \
  --nofollow-import-to=transformers.models.qwen3_moe \
  --nofollow-import-to=transformers.models.qwen3_next \
  --nofollow-import-to=transformers.models.qwen3_omni_moe \
  --nofollow-import-to=transformers.models.qwen3_vl \
  --nofollow-import-to=transformers.models.qwen3_vl_moe \
  --nofollow-import-to=transformers.models.rag \
  --nofollow-import-to=transformers.models.recurrent_gemma \
  --nofollow-import-to=transformers.models.reformer \
  --nofollow-import-to=transformers.models.regnet \
  --nofollow-import-to=transformers.models.rembert \
  --nofollow-import-to=transformers.models.resnet \
  --nofollow-import-to=transformers.models.rf_detr \
  --nofollow-import-to=transformers.models.roberta_prelayernorm \
  --nofollow-import-to=transformers.models.roc_bert \
  --nofollow-import-to=transformers.models.roformer \
  --nofollow-import-to=transformers.models.rt_detr \
  --nofollow-import-to=transformers.models.rt_detr_v2 \
  --nofollow-import-to=transformers.models.rwkv \
  --nofollow-import-to=transformers.models.sam \
  --nofollow-import-to=transformers.models.sam2 \
  --nofollow-import-to=transformers.models.sam2_video \
  --nofollow-import-to=transformers.models.sam3 \
  --nofollow-import-to=transformers.models.sam3_lite_text \
  --nofollow-import-to=transformers.models.sam3_tracker \
  --nofollow-import-to=transformers.models.sam3_tracker_video \
  --nofollow-import-to=transformers.models.sam3_video \
  --nofollow-import-to=transformers.models.sam_hq \
  --nofollow-import-to=transformers.models.sapiens2 \
  --nofollow-import-to=transformers.models.seamless_m4t \
  --nofollow-import-to=transformers.models.seamless_m4t_v2 \
  --nofollow-import-to=transformers.models.seed_oss \
  --nofollow-import-to=transformers.models.segformer \
  --nofollow-import-to=transformers.models.seggpt \
  --nofollow-import-to=transformers.models.sew \
  --nofollow-import-to=transformers.models.sew_d \
  --nofollow-import-to=transformers.models.shieldgemma2 \
  --nofollow-import-to=transformers.models.siglip \
  --nofollow-import-to=transformers.models.siglip2 \
  --nofollow-import-to=transformers.models.slanet \
  --nofollow-import-to=transformers.models.slanext \
  --nofollow-import-to=transformers.models.smollm3 \
  --nofollow-import-to=transformers.models.smolvlm \
  --nofollow-import-to=transformers.models.solar_open \
  --nofollow-import-to=transformers.models.speech_encoder_decoder \
  --nofollow-import-to=transformers.models.speech_to_text \
  --nofollow-import-to=transformers.models.speecht5 \
  --nofollow-import-to=transformers.models.splinter \
  --nofollow-import-to=transformers.models.squeezebert \
  --nofollow-import-to=transformers.models.stablelm \
  --nofollow-import-to=transformers.models.starcoder2 \
  --nofollow-import-to=transformers.models.superglue \
  --nofollow-import-to=transformers.models.superpoint \
  --nofollow-import-to=transformers.models.swiftformer \
  --nofollow-import-to=transformers.models.swin \
  --nofollow-import-to=transformers.models.swin2sr \
  --nofollow-import-to=transformers.models.swinv2 \
  --nofollow-import-to=transformers.models.switch_transformers \
  --nofollow-import-to=transformers.models.t5 \
  --nofollow-import-to=transformers.models.t5gemma \
  --nofollow-import-to=transformers.models.t5gemma2 \
  --nofollow-import-to=transformers.models.table_transformer \
  --nofollow-import-to=transformers.models.tapas \
  --nofollow-import-to=transformers.models.textnet \
  --nofollow-import-to=transformers.models.time_series_transformer \
  --nofollow-import-to=transformers.models.timesfm \
  --nofollow-import-to=transformers.models.timesfm2_5 \
  --nofollow-import-to=transformers.models.timesformer \
  --nofollow-import-to=transformers.models.timm_backbone \
  --nofollow-import-to=transformers.models.timm_wrapper \
  --nofollow-import-to=transformers.models.tvp \
  --nofollow-import-to=transformers.models.udop \
  --nofollow-import-to=transformers.models.umt5 \
  --nofollow-import-to=transformers.models.unispeech \
  --nofollow-import-to=transformers.models.unispeech_sat \
  --nofollow-import-to=transformers.models.univnet \
  --nofollow-import-to=transformers.models.upernet \
  --nofollow-import-to=transformers.models.uvdoc \
  --nofollow-import-to=transformers.models.vaultgemma \
  --nofollow-import-to=transformers.models.vibevoice_acoustic_tokenizer \
  --nofollow-import-to=transformers.models.vibevoice_asr \
  --nofollow-import-to=transformers.models.video_llama_3 \
  --nofollow-import-to=transformers.models.video_llava \
  --nofollow-import-to=transformers.models.videomae \
  --nofollow-import-to=transformers.models.videomt \
  --nofollow-import-to=transformers.models.vilt \
  --nofollow-import-to=transformers.models.vipllava \
  --nofollow-import-to=transformers.models.vision_text_dual_encoder \
  --nofollow-import-to=transformers.models.visual_bert \
  --nofollow-import-to=transformers.models.vit_mae \
  --nofollow-import-to=transformers.models.vit_msn \
  --nofollow-import-to=transformers.models.vitdet \
  --nofollow-import-to=transformers.models.vitmatte \
  --nofollow-import-to=transformers.models.vitpose \
  --nofollow-import-to=transformers.models.vitpose_backbone \
  --nofollow-import-to=transformers.models.vits \
  --nofollow-import-to=transformers.models.vivit \
  --nofollow-import-to=transformers.models.vjepa2 \
  --nofollow-import-to=transformers.models.voxtral \
  --nofollow-import-to=transformers.models.voxtral_realtime \
  --nofollow-import-to=transformers.models.wav2vec2 \
  --nofollow-import-to=transformers.models.wav2vec2_bert \
  --nofollow-import-to=transformers.models.wav2vec2_conformer \
  --nofollow-import-to=transformers.models.wav2vec2_phoneme \
  --nofollow-import-to=transformers.models.wav2vec2_with_lm \
  --nofollow-import-to=transformers.models.wavlm \
  --nofollow-import-to=transformers.models.whisper \
  --nofollow-import-to=transformers.models.x_clip \
  --nofollow-import-to=transformers.models.xcodec \
  --nofollow-import-to=transformers.models.xglm \
  --nofollow-import-to=transformers.models.xlm \
  --nofollow-import-to=transformers.models.xlm_roberta \
  --nofollow-import-to=transformers.models.xlm_roberta_xl \
  --nofollow-import-to=transformers.models.xlnet \
  --nofollow-import-to=transformers.models.xlstm \
  --nofollow-import-to=transformers.models.xmod \
  --nofollow-import-to=transformers.models.yolos \
  --nofollow-import-to=transformers.models.yoso \
  --nofollow-import-to=transformers.models.youtu \
  --nofollow-import-to=transformers.models.zamba \
  --nofollow-import-to=transformers.models.zamba2 \
  --nofollow-import-to=transformers.models.zoedepth \
  --nofollow-import-to=transformers.optimization \
  --nofollow-import-to=transformers.pipelines \
  --nofollow-import-to=transformers.testing_utils \
  --nofollow-import-to=transformers.tools \
  --nofollow-import-to=transformers.trainer \
  --nofollow-import-to=transformers.trainer_utils \
  --nofollow-import-to=transformers.training_args 

# verify staged output before creating archive
STAGE_DIST="$STAGE_DIR/textum.dist"
if [[ ! -d "$STAGE_DIST" ]]; then
  echo "error: expected staged dist folder not found at: $STAGE_DIST" >&2
  exit 1
fi

if [[ -x "$STAGE_DIST/textum.bin" ]]; then
  BUILT_BIN="$STAGE_DIST/textum.bin"
elif [[ -x "$STAGE_DIST/textum" ]]; then
  BUILT_BIN="$STAGE_DIST/textum"
else
  echo "error: compiled Textum executable not found or not executable in $STAGE_DIST" >&2
  exit 1
fi
echo "verified executable: $BUILT_BIN"

STAGE_SHM_MANAGER="$STAGE_DIST/torch/bin/torch_shm_manager"
if [[ ! -f "$STAGE_SHM_MANAGER" ]]; then
  echo "error: torch_shm_manager missing from staged dist: $STAGE_SHM_MANAGER" >&2
  exit 1
fi
if [[ ! -x "$STAGE_SHM_MANAGER" ]]; then
  echo "warning: torch_shm_manager lost executable bit during packaging; restoring +x" >&2
  chmod +x "$STAGE_SHM_MANAGER"
fi
if [[ ! -x "$STAGE_SHM_MANAGER" ]]; then
  echo "error: torch_shm_manager is not executable in staged dist: $STAGE_SHM_MANAGER" >&2
  exit 1
fi

for rel_path in "${REQUIRED_RESOURCES[@]}"; do
  if [[ ! -f "$STAGE_DIST/$rel_path" ]]; then
    echo "error: required resource missing from staged dist: $STAGE_DIST/$rel_path" >&2
    exit 1
  fi
done

if [[ ${#PRESENT_MODEL_DIRS[@]} -gt 0 ]]; then
  for model_dir in "${PRESENT_MODEL_DIRS[@]}"; do
    if [[ ! -d "$STAGE_DIST/resources/models/$model_dir" ]] || [[ -z "$(ls -A "$STAGE_DIST/resources/models/$model_dir")" ]]; then
      echo "error: model directory missing or empty in staged dist: resources/models/$model_dir" >&2
      exit 1
    fi
  done
fi

# create tar.gz archive in staging dir and publish only after verification succeeds
PLATFORM_NAME="linux"
TAR_NAME="textum-dist-$PLATFORM_NAME.tar.gz"
TMP_TAR="$STAGE_DIR/$TAR_NAME"
FINAL_DIST="$DIST_DIR/textum.dist"
FINAL_TAR="$DIST_DIR/$TAR_NAME"

echo "creating tar.gz archive: $FINAL_TAR"
tar -C "$STAGE_DIR" -czf "$TMP_TAR" textum.dist

SHM_TAR_MODE="$(tar -tvzf "$TMP_TAR" textum.dist/torch/bin/torch_shm_manager | awk 'NR==1 {print $1}')"
if [[ -z "$SHM_TAR_MODE" || "$SHM_TAR_MODE" != *x* ]]; then
  echo "error: archived torch_shm_manager is missing or not executable (mode: ${SHM_TAR_MODE:-missing})" >&2
  exit 1
fi
echo "verified archived torch_shm_manager mode: $SHM_TAR_MODE"

rm -rf "$FINAL_DIST"
mv "$STAGE_DIST" "$FINAL_DIST"
mv -f "$TMP_TAR" "$FINAL_TAR"
echo "tar.gz archive created successfully: $FINAL_TAR"
