param(
  [switch]$Install,
  [switch]$Build,
  [switch]$Run,
  [switch]$Yes,
  [string]$Version = '',
  [string]$Python = '',
  [int]$Jobs = 0,
  [switch]$LowMemory,
  [switch]$NoLto,
  [switch]$ShowProgress,
  [switch]$CleanBuildDir,
  [switch]$CleanVenvAfterBuild,
  [switch]$FastZip
)
$ErrorActionPreference = 'Stop'

# helper function to write timestamped log messages
function Write-Log {
  param([string]$Message, [string]$Color = "White")
  $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
  if ($Color -eq "White") {
    Write-Host "[$timestamp] $Message"
  } else {
    Write-Host "[$timestamp] $Message" -ForegroundColor $Color
  }
}

# helper function to abort when a native executable exits non-zero
function Assert-LastExitCode {
  param([string]$StepName)
  if ($LASTEXITCODE -ne 0) {
    throw "$StepName failed with exit code $LASTEXITCODE"
  }
}

# verify an interpreter is Python 3.12.x (--mingw64 on Python 3.13+ is experimental)
function Assert-Python312 {
  param(
    [string]$PythonExecutable,
    [string]$Context = "Python interpreter"
  )
  $pyVersion = & $PythonExecutable -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
  if ($LASTEXITCODE -ne 0) {
    throw "Failed to query Python version for $Context ($PythonExecutable) (exit code $LASTEXITCODE)"
  }
  $versionText = ($pyVersion | Out-String).Trim()
  if ($versionText -notmatch '^3\.12\.') {
    throw "$Context must be Python 3.12.x for Windows Nuitka --mingw64 builds, found $versionText ($PythonExecutable). Remove .venv-windows and recreate it with Python 3.12."
  }
  Write-Log "Verified ${Context}: Python $versionText"
}

########################################################
# VERSION used for metadata and artifact naming
$VERSION = '0.3.0'
########################################################
if (-not [string]::IsNullOrWhiteSpace($Version)) {
  $VERSION = $Version.Trim()
}

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPath = Join-Path $root '.venv-windows'
$venvPython = Join-Path $venvPath 'Scripts/python.exe'
$requirements = Join-Path $root 'requirements.txt'
$main = Join-Path $root 'textum.py'

# verify installed PyTorch/torchvision CUDA 12.8 build and report runtime GPU info
function Test-GPUSupport {
  Write-Log "verifying PyTorch CUDA 12.8 build and checking gpu support..."
  & $venvPython -c @"
import sys
import torch
import torchvision
print(f'PyTorch version: {torch.__version__}')
print(f'Torchvision version: {torchvision.__version__}')
print(f'Built CUDA version: {torch.version.cuda}')
if not torch.__version__.startswith('2.8.0+cu128') or torch.version.cuda != '12.8':
    print('ERROR: expected torch==2.8.0+cu128 (CUDA 12.8 build)', file=sys.stderr)
    raise SystemExit(1)
if not torchvision.__version__.startswith('0.23.0+cu128'):
    print('ERROR: expected torchvision==0.23.0+cu128 (CUDA 12.8 build)', file=sys.stderr)
    raise SystemExit(1)
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU count: {torch.cuda.device_count()}')
    print(f'GPU name: {torch.cuda.get_device_name(0)}')
else:
    print('no gpu detected (CUDA 12.8 wheels are installed)')
"@
  Assert-LastExitCode "PyTorch CUDA 12.8 build verification"
}

if ($Run) {
  if (-not (Test-Path $main)) {
    throw "textum.py not found at $main"
  }
  if (-not (Test-Path $venvPython)) {
    throw "venv not found. run with -Install first: $venvPython"
  }
  Push-Location $root
  try {
    & $venvPython $main
    exit $LASTEXITCODE
  } finally {
    Pop-Location
  }
}

if ($Install) {
  Push-Location $root
  try {
    if (-not (Test-Path $venvPath)) {
      Write-Log "creating Python 3.12 venv at $venvPath"
      if (-not [string]::IsNullOrWhiteSpace($Python)) {
        Write-Log "using explicit python executable: $Python"
        Assert-Python312 -PythonExecutable $Python -Context 'specified python'
        & $Python -m venv $venvPath
        Assert-LastExitCode "Creating Python 3.12 venv"
      } else {
        $py = Get-Command py -ErrorAction SilentlyContinue
        if ($py) {
          & $py.Path -3.12 -m venv $venvPath
          Assert-LastExitCode "Creating Python 3.12 venv via py -3.12"
        } else {
          Assert-Python312 -PythonExecutable 'python' -Context 'system python'
          & python -m venv $venvPath
          Assert-LastExitCode "Creating Python 3.12 venv"
        }
      }
    } else {
      Write-Log "venv already exists, validating Python 3.12 version"
    }

    if (-not (Test-Path $venvPython)) {
      throw "python executable not found in venv: $venvPython"
    }
    Assert-Python312 -PythonExecutable $venvPython -Context '.venv-windows'

    Write-Log "installing pip 25.0.1"
    & $venvPython -m pip install pip==25.0.1
    Assert-LastExitCode "Installing pip 25.0.1"

    # sync venv to match requirements.txt exactly (installs all packages and removes unwanted ones)
    if (-not (Test-Path $requirements)) {
      throw "requirements.txt not found at $requirements"
    }

    Write-Log "installing pip-tools"
    & $venvPython -m pip install -q pip-tools
    Assert-LastExitCode "Installing pip-tools"

    Write-Log "syncing venv to requirements.txt..."
    & $venvPython -m piptools sync $requirements
    Assert-LastExitCode "Syncing venv to requirements.txt"
    Write-Log "venv synced"

    # install windows-specific torch/torchvision CUDA 12.8 wheels explicitly
    Write-Log "installing pytorch with cuda 12.8 support for windows"
    & $venvPython -m pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
    Assert-LastExitCode "Installing PyTorch CUDA 12.8 wheels"

    Test-GPUSupport

    Write-Log "dependencies installed successfully" -Color Green
    exit 0
  } finally {
    Pop-Location
  }
}

if ($Build) {
  # confirm version before proceeding
  Write-Log "Current VERSION: $VERSION" -Color Yellow
  if (-not $Yes) {
    $confirm = Read-Host "Is this version correct? (y/N)"
    if ($confirm -ne 'y' -and $confirm -ne 'Y') {
        Write-Log "Please update the VERSION variable and run the script again." -Color Red
        exit 1
    }
  } else {
    Write-Log "Non-interactive build confirmed (-Yes)" -Color Yellow
  }

  $buildStart = Get-Date
  Write-Log "build started at $buildStart"
  if (-not (Test-Path $venvPython)) {
    throw "venv not found. run with -Install first: $venvPython"
  }

  Push-Location $root
  try {
    Assert-Python312 -PythonExecutable $venvPython -Context '.venv-windows'

    $nuitkaVersionOutput = & $venvPython -m nuitka --version
    Assert-LastExitCode "Nuitka version check"
    $nuitkaVersion = ($nuitkaVersionOutput | Select-Object -First 1)
    Write-Log "using Nuitka: $nuitkaVersion"

    # verify installed CUDA 12.8 wheels and report GPU info before building
    Test-GPUSupport

    # check for required files before building
    Write-Log "checking for PIL python files..."
    $pilPath = Join-Path "$venvPath/Lib/site-packages/" "PIL"
    if (-not (Test-Path $pilPath)) {
      throw "PIL path not found at $pilPath"
    }
    Write-Log "Found PIL path at: $pilPath"

    Write-Log "checking for Pillow distinfo metadata..."
    $pillowMetadata = Get-ChildItem -Path "$venvPath/Lib/site-packages/" -Name "*pillow*.dist-info" -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $pillowMetadata) {
      throw "Pillow metadata not found in site-packages"
    }
    $pillowMetadataPath = Join-Path "$venvPath/Lib/site-packages/" $pillowMetadata
    Write-Log "Found Pillow metadata at: $pillowMetadataPath"

    $requiredResources = @(
      'resources/branding/textum-T-icon.png',
      'resources/check.txt',
      'resources/sfx/mixkit-positive-notification-951.wav',
      'resources/words/ws_DE.txt',
      'resources/words/ws_EN.txt',
      'resources/words/ws_NL.txt'
    )
    foreach ($relPath in $requiredResources) {
      $fullResourcePath = Join-Path $root $relPath
      if (-not (Test-Path -LiteralPath $fullResourcePath -PathType Leaf)) {
        throw "Required resource missing before build: $relPath"
      }
    }

    $distDir = Join-Path $root 'dist'
    New-Item -ItemType Directory -Path $distDir -Force | Out-Null
    $stageDir = Join-Path $distDir ('.build-windows-' + [System.Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $stageDir -Force | Out-Null
    $reportPath = Join-Path $root 'nuitka-report.xml'
    $verbosePath = Join-Path $root 'nuitka-verbose.txt'

    try {
      $jobCount = if ($Jobs -gt 0) { $Jobs } else { [System.Environment]::ProcessorCount }
      Write-Log "using $jobCount parallel build job(s)"

      # NOTE: --nofollow-import-to=torchvision excludes torchvision (it is not bundled as bytecode)
      # keep for the initial Nuitka 4.x baseline and audit YOLO/Churro + native Qt file dialogs
      $nuitkaArgs = @(
        'textum.py',
        '--mingw64',
        "--jobs=$jobCount",
        '--file-description="Textum: handwritten and printed text recognition"',
        '--mode=standalone',
        '--assume-yes-for-downloads',
        '--windows-console-mode=attach',
        '--windows-icon-from-ico=resources/branding/textum-T-icon.png',
        '--company-name=Textum',
        '--product-name=Textum',
        "--file-version=$VERSION",
        "--product-version=$VERSION",
        '--enable-plugin=pyside6',
        "--output-dir=$stageDir",
        '--include-package=transformers.models.kosmos2_5',
        '--include-package=transformers.models.trocr',
        '--include-package=transformers.models.qwen2',
        '--include-package=transformers.models.qwen2_vl',
        '--include-package=transformers.models.qwen2_5_vl',
        '--include-module=PIL.Image',
        '--include-package-data=ultralytics',
        '--include-package-data=certifi',
        '--include-distribution-metadata=pillow',
        '--include-distribution-metadata=matplotlib',
        '--include-data-dir=./resources/branding=./resources/branding',
        '--include-data-dir=./resources/fonts=./resources/fonts',
        '--include-data-dir=./resources/sfx=./resources/sfx',
        '--include-data-dir=./resources/words=./resources/words',
        '--include-data-files=./resources/check.txt=./resources/check.txt',
        "--report=$reportPath",
        "--verbose-output=$verbosePath",
        '--module-parameter=torch-disable-jit=yes'
      )

  if ($LowMemory) {
    Write-Log "enabling Nuitka --low-memory mode" -Color Yellow
    $nuitkaArgs += '--low-memory'
  }

  if ($NoLto) {
    Write-Log "disabling Nuitka LTO (--lto=no)" -Color Yellow
    $nuitkaArgs += '--lto=no'
  }

  if ($ShowProgress) {
    Write-Log "enabling Nuitka progress logging (--show-progress)" -Color Yellow
    $nuitkaArgs += '--show-progress'
  }

  # add basic exclusions
  $basicExclusions = @(
    'colorthief',
    'diffusers',
    'distutils',
    'evaluate',
    'fitz.annot',
    'fitz.font',
    'fitz.geometry',
    'fitz.link',
    'fitz.outline',
    'fitz.story',
    'fitz.table',
    'fitz.textpage',
    'fitz.textsearch',
    'fitz.tools',
    'fitz.utils',
    'fitz.widget',
    'fitz.xml2text',
    'hf_xet',
    'huggingface_hub.inference',
    'huggingface_hub.tools',
    'IPython',
    'IPython.*',
    'jupyter',
    'jupyter.*',
    'nbformat',
    'notebook',
    'numpy.distutils',
    'numpy.matlib',
    'pkg_resources',
    'pymupdf.font',
    'PySide6.Qt3DCore',
    'PySide6.QtBluetooth',
    'PySide6.QtCharts',
    'PySide6.QtDataVisualization',
    'PySide6.QtLocation',
    'PySide6.QtPositioning',
    'PySide6.QtQml',
    'PySide6.QtQuick',
    'PySide6.QtSensors',
    'PySide6.QtSql',
    'PySide6.QtWebEngine',
    'PySide6.QtWebEngineWidgets',
    'setuptools',
    'torch.utils.benchmark',
    'torch.utils.cpp_extension',
    'torch.utils.mobile_optimizer',
    'torch.utils.tensorboard',
    'torchvision',
    'tqdm.notebook'
  )

  foreach ($exclusion in $basicExclusions) {
    $nuitkaArgs += "--nofollow-import-to=$exclusion"
  }

  # add all transformers model exclusions
  $transformersExclusions = @(
    'transformers.agents',
    'transformers.benchmark',
    'transformers.benchmark.benchmark',
    'transformers.benchmark.benchmark_args',
    'transformers.benchmark.benchmark_utils',
    'transformers.commands',
    'transformers.convert_graph_to_onnx',
    'transformers.convert_pytorch_checkpoint_to_tf2',
    'transformers.data',
    'transformers.debug_utils',
    'transformers.models.afmoe',
    'transformers.models.aimv2',
    'transformers.models.albert',
    'transformers.models.align',
    'transformers.models.altclip',
    'transformers.models.apertus',
    'transformers.models.arcee',
    'transformers.models.aria',
    'transformers.models.audio_spectrogram_transformer',
    'transformers.models.audioflamingo3',
    'transformers.models.autoformer',
    'transformers.models.aya_vision',
    'transformers.models.bamba',
    'transformers.models.bark',
    'transformers.models.bart',
    'transformers.models.barthez',
    'transformers.models.bartpho',
    'transformers.models.beit',
    'transformers.models.bert',
    'transformers.models.bert_generation',
    'transformers.models.bert_japanese',
    'transformers.models.bertweet',
    'transformers.models.big_bird',
    'transformers.models.bigbird_pegasus',
    'transformers.models.biogpt',
    'transformers.models.bit',
    'transformers.models.bitnet',
    'transformers.models.blenderbot',
    'transformers.models.blenderbot_small',
    'transformers.models.blip',
    'transformers.models.blip_2',
    'transformers.models.bloom',
    'transformers.models.blt',
    'transformers.models.bridgetower',
    'transformers.models.bros',
    'transformers.models.byt5',
    'transformers.models.camembert',
    'transformers.models.canine',
    'transformers.models.chameleon',
    'transformers.models.chinese_clip',
    'transformers.models.chmv2',
    'transformers.models.clap',
    'transformers.models.clip',
    'transformers.models.clipseg',
    'transformers.models.clvp',
    'transformers.models.code_llama',
    'transformers.models.codegen',
    'transformers.models.cohere',
    'transformers.models.cohere2',
    'transformers.models.cohere2_moe',
    'transformers.models.cohere2_vision',
    'transformers.models.cohere_asr',
    'transformers.models.colmodernvbert',
    'transformers.models.colpali',
    'transformers.models.colqwen2',
    'transformers.models.conditional_detr',
    'transformers.models.convbert',
    'transformers.models.convnext',
    'transformers.models.convnextv2',
    'transformers.models.cpm',
    'transformers.models.cpmant',
    'transformers.models.csm',
    'transformers.models.ctrl',
    'transformers.models.cvt',
    'transformers.models.cwm',
    'transformers.models.d_fine',
    'transformers.models.dab_detr',
    'transformers.models.dac',
    'transformers.models.data2vec',
    'transformers.models.dbrx',
    'transformers.models.deberta',
    'transformers.models.deberta_v2',
    'transformers.models.decision_transformer',
    'transformers.models.deepseek_ocr2',
    'transformers.models.deepseek_v2',
    'transformers.models.deepseek_v3',
    'transformers.models.deepseek_v4',
    'transformers.models.deepseek_vl',
    'transformers.models.deepseek_vl_hybrid',
    'transformers.models.deformable_detr',
    'transformers.models.deimv2',
    'transformers.models.deit',
    'transformers.models.depth_anything',
    'transformers.models.depth_pro',
    'transformers.models.detr',
    'transformers.models.dia',
    'transformers.models.dialogpt',
    'transformers.models.diffllama',
    'transformers.models.dinat',
    'transformers.models.dinov2',
    'transformers.models.dinov2_with_registers',
    'transformers.models.dinov3_convnext',
    'transformers.models.dinov3_vit',
    'transformers.models.distilbert',
    'transformers.models.dit',
    'transformers.models.doge',
    'transformers.models.donut',
    'transformers.models.dots1',
    'transformers.models.dpr',
    'transformers.models.dpt',
    'transformers.models.edgetam',
    'transformers.models.edgetam_video',
    'transformers.models.efficientloftr',
    'transformers.models.efficientnet',
    'transformers.models.electra',
    'transformers.models.emu3',
    'transformers.models.encodec',
    'transformers.models.eomt',
    'transformers.models.eomt_dinov3',
    'transformers.models.ernie',
    'transformers.models.ernie4_5',
    'transformers.models.ernie4_5_moe',
    'transformers.models.ernie4_5_vl_moe',
    'transformers.models.esm',
    'transformers.models.eurobert',
    'transformers.models.evolla',
    'transformers.models.exaone4',
    'transformers.models.exaone4_5',
    'transformers.models.exaone_moe',
    'transformers.models.falcon',
    'transformers.models.falcon_h1',
    'transformers.models.falcon_mamba',
    'transformers.models.fast_vlm',
    'transformers.models.fastspeech2_conformer',
    'transformers.models.flaubert',
    'transformers.models.flava',
    'transformers.models.flex_olmo',
    'transformers.models.florence2',
    'transformers.models.fnet',
    'transformers.models.focalnet',
    'transformers.models.fsmt',
    'transformers.models.funnel',
    'transformers.models.fuyu',
    'transformers.models.gemma',
    'transformers.models.gemma2',
    'transformers.models.gemma3',
    'transformers.models.gemma3n',
    'transformers.models.gemma4',
    'transformers.models.gemma4_assistant',
    'transformers.models.gemma4_unified',
    'transformers.models.gemma4_unified_assistant',
    'transformers.models.git',
    'transformers.models.glm',
    'transformers.models.glm4',
    'transformers.models.glm46v',
    'transformers.models.glm4_moe',
    'transformers.models.glm4_moe_lite',
    'transformers.models.glm4v',
    'transformers.models.glm4v_moe',
    'transformers.models.glm_image',
    'transformers.models.glm_moe_dsa',
    'transformers.models.glm_ocr',
    'transformers.models.glmasr',
    'transformers.models.glmga',
    'transformers.models.glpn',
    'transformers.models.got_ocr2',
    'transformers.models.gpt2',
    'transformers.models.gpt_bigcode',
    'transformers.models.gpt_neo',
    'transformers.models.gpt_neox',
    'transformers.models.gpt_neox_japanese',
    'transformers.models.gpt_oss',
    'transformers.models.gpt_sw3',
    'transformers.models.gptj',
    'transformers.models.granite',
    'transformers.models.granite4_vision',
    'transformers.models.granite_speech',
    'transformers.models.granite_speech_plus',
    'transformers.models.granitemoe',
    'transformers.models.granitemoehybrid',
    'transformers.models.granitemoeshared',
    'transformers.models.grounding_dino',
    'transformers.models.groupvit',
    'transformers.models.helium',
    'transformers.models.herbert',
    'transformers.models.hgnet_v2',
    'transformers.models.hiera',
    'transformers.models.higgs_audio_v2',
    'transformers.models.higgs_audio_v2_tokenizer',
    'transformers.models.hrm_text',
    'transformers.models.hubert',
    'transformers.models.hunyuan_v1_dense',
    'transformers.models.hunyuan_v1_moe',
    'transformers.models.hy_v3',
    'transformers.models.hyperclovax',
    'transformers.models.ibert',
    'transformers.models.idefics',
    'transformers.models.idefics2',
    'transformers.models.idefics3',
    'transformers.models.ijepa',
    'transformers.models.imagegpt',
    'transformers.models.informer',
    'transformers.models.instructblip',
    'transformers.models.instructblipvideo',
    'transformers.models.internvl',
    'transformers.models.jais2',
    'transformers.models.jamba',
    'transformers.models.janus',
    'transformers.models.jetmoe',
    'transformers.models.jina_embeddings_v3',
    'transformers.models.kosmos2',
    'transformers.models.kyutai_speech_to_text',
    'transformers.models.laguna',
    'transformers.models.lasr',
    'transformers.models.layoutlm',
    'transformers.models.layoutlmv2',
    'transformers.models.layoutlmv3',
    'transformers.models.layoutxlm',
    'transformers.models.led',
    'transformers.models.levit',
    'transformers.models.lfm2',
    'transformers.models.lfm2_moe',
    'transformers.models.lfm2_vl',
    'transformers.models.lightglue',
    'transformers.models.lighton_ocr',
    'transformers.models.lilt',
    'transformers.models.llama',
    'transformers.models.llama4',
    'transformers.models.llava',
    'transformers.models.llava_next',
    'transformers.models.llava_next_video',
    'transformers.models.llava_onevision',
    'transformers.models.longcat_flash',
    'transformers.models.longformer',
    'transformers.models.longt5',
    'transformers.models.luke',
    'transformers.models.lw_detr',
    'transformers.models.lxmert',
    'transformers.models.m2m_100',
    'transformers.models.mamba',
    'transformers.models.mamba2',
    'transformers.models.marian',
    'transformers.models.markuplm',
    'transformers.models.mask2former',
    'transformers.models.maskformer',
    'transformers.models.mbart',
    'transformers.models.mbart50',
    'transformers.models.megatron_bert',
    'transformers.models.megatron_gpt2',
    'transformers.models.mellum',
    'transformers.models.metaclip_2',
    'transformers.models.mgp_str',
    'transformers.models.mimi',
    'transformers.models.minicpmv4_6',
    'transformers.models.minimax',
    'transformers.models.minimax_m2',
    'transformers.models.ministral',
    'transformers.models.ministral3',
    'transformers.models.mistral',
    'transformers.models.mistral3',
    'transformers.models.mistral4',
    'transformers.models.mixtral',
    'transformers.models.mlcd',
    'transformers.models.mllama',
    'transformers.models.mluke',
    'transformers.models.mm_grounding_dino',
    'transformers.models.mobilebert',
    'transformers.models.mobilenet_v1',
    'transformers.models.mobilenet_v2',
    'transformers.models.mobilevit',
    'transformers.models.mobilevitv2',
    'transformers.models.modernbert',
    'transformers.models.modernbert_decoder',
    'transformers.models.modernvbert',
    'transformers.models.moonshine',
    'transformers.models.moonshine_streaming',
    'transformers.models.moshi',
    'transformers.models.mpnet',
    'transformers.models.mpt',
    'transformers.models.mra',
    'transformers.models.mt5',
    'transformers.models.musicflamingo',
    'transformers.models.musicgen',
    'transformers.models.musicgen_melody',
    'transformers.models.mvp',
    'transformers.models.myt5',
    'transformers.models.nanochat',
    'transformers.models.nemotron',
    'transformers.models.nemotron_h',
    'transformers.models.nllb',
    'transformers.models.nllb_moe',
    'transformers.models.nomic_bert',
    'transformers.models.nougat',
    'transformers.models.nystromformer',
    'transformers.models.olmo',
    'transformers.models.olmo2',
    'transformers.models.olmo3',
    'transformers.models.olmo_hybrid',
    'transformers.models.olmoe',
    'transformers.models.omdet_turbo',
    'transformers.models.oneformer',
    'transformers.models.openai',
    'transformers.models.openai_privacy_filter',
    'transformers.models.opt',
    'transformers.models.ovis2',
    'transformers.models.owlv2',
    'transformers.models.owlvit',
    'transformers.models.paddleocr_vl',
    'transformers.models.paligemma',
    'transformers.models.parakeet',
    'transformers.models.patchtsmixer',
    'transformers.models.patchtst',
    'transformers.models.pe_audio',
    'transformers.models.pe_audio_video',
    'transformers.models.pe_video',
    'transformers.models.pegasus',
    'transformers.models.pegasus_x',
    'transformers.models.perceiver',
    'transformers.models.perception_lm',
    'transformers.models.persimmon',
    'transformers.models.phi',
    'transformers.models.phi3',
    'transformers.models.phi4_multimodal',
    'transformers.models.phimoe',
    'transformers.models.phobert',
    'transformers.models.pi0',
    'transformers.models.pix2struct',
    'transformers.models.pixio',
    'transformers.models.pixtral',
    'transformers.models.plbart',
    'transformers.models.poolformer',
    'transformers.models.pop2piano',
    'transformers.models.pp_chart2table',
    'transformers.models.pp_doclayout_v2',
    'transformers.models.pp_doclayout_v3',
    'transformers.models.pp_formulanet',
    'transformers.models.pp_lcnet',
    'transformers.models.pp_lcnet_v3',
    'transformers.models.pp_lcnet_v4',
    'transformers.models.pp_ocrv5_mobile_det',
    'transformers.models.pp_ocrv5_mobile_rec',
    'transformers.models.pp_ocrv5_server_det',
    'transformers.models.pp_ocrv5_server_rec',
    'transformers.models.pp_ocrv6_medium_det',
    'transformers.models.pp_ocrv6_small_det',
    'transformers.models.pp_ocrv6_small_rec',
    'transformers.models.pp_ocrv6_tiny_rec',
    'transformers.models.prompt_depth_anything',
    'transformers.models.prophetnet',
    'transformers.models.pvt',
    'transformers.models.pvt_v2',
    'transformers.models.qianfan_ocr',
    'transformers.models.qwen2_5_omni',
    'transformers.models.qwen2_audio',
    'transformers.models.qwen2_moe',
    'transformers.models.qwen3',
    'transformers.models.qwen3_5',
    'transformers.models.qwen3_5_moe',
    'transformers.models.qwen3_moe',
    'transformers.models.qwen3_next',
    'transformers.models.qwen3_omni_moe',
    'transformers.models.qwen3_vl',
    'transformers.models.qwen3_vl_moe',
    'transformers.models.rag',
    'transformers.models.recurrent_gemma',
    'transformers.models.reformer',
    'transformers.models.regnet',
    'transformers.models.rembert',
    'transformers.models.resnet',
    'transformers.models.rf_detr',
    'transformers.models.roberta_prelayernorm',
    'transformers.models.roc_bert',
    'transformers.models.roformer',
    'transformers.models.rt_detr',
    'transformers.models.rt_detr_v2',
    'transformers.models.rwkv',
    'transformers.models.sam',
    'transformers.models.sam2',
    'transformers.models.sam2_video',
    'transformers.models.sam3',
    'transformers.models.sam3_lite_text',
    'transformers.models.sam3_tracker',
    'transformers.models.sam3_tracker_video',
    'transformers.models.sam3_video',
    'transformers.models.sam_hq',
    'transformers.models.sapiens2',
    'transformers.models.seamless_m4t',
    'transformers.models.seamless_m4t_v2',
    'transformers.models.seed_oss',
    'transformers.models.segformer',
    'transformers.models.seggpt',
    'transformers.models.sew',
    'transformers.models.sew_d',
    'transformers.models.shieldgemma2',
    'transformers.models.siglip',
    'transformers.models.siglip2',
    'transformers.models.slanet',
    'transformers.models.slanext',
    'transformers.models.smollm3',
    'transformers.models.smolvlm',
    'transformers.models.solar_open',
    'transformers.models.speech_encoder_decoder',
    'transformers.models.speech_to_text',
    'transformers.models.speecht5',
    'transformers.models.splinter',
    'transformers.models.squeezebert',
    'transformers.models.stablelm',
    'transformers.models.starcoder2',
    'transformers.models.superglue',
    'transformers.models.superpoint',
    'transformers.models.swiftformer',
    'transformers.models.swin',
    'transformers.models.swin2sr',
    'transformers.models.swinv2',
    'transformers.models.switch_transformers',
    'transformers.models.t5',
    'transformers.models.t5gemma',
    'transformers.models.t5gemma2',
    'transformers.models.table_transformer',
    'transformers.models.tapas',
    'transformers.models.textnet',
    'transformers.models.time_series_transformer',
    'transformers.models.timesfm',
    'transformers.models.timesfm2_5',
    'transformers.models.timesformer',
    'transformers.models.timm_backbone',
    'transformers.models.timm_wrapper',
    'transformers.models.tvp',
    'transformers.models.udop',
    'transformers.models.umt5',
    'transformers.models.unispeech',
    'transformers.models.unispeech_sat',
    'transformers.models.univnet',
    'transformers.models.upernet',
    'transformers.models.uvdoc',
    'transformers.models.vaultgemma',
    'transformers.models.vibevoice_acoustic_tokenizer',
    'transformers.models.vibevoice_asr',
    'transformers.models.video_llama_3',
    'transformers.models.video_llava',
    'transformers.models.videomae',
    'transformers.models.videomt',
    'transformers.models.vilt',
    'transformers.models.vipllava',
    'transformers.models.vision_text_dual_encoder',
    'transformers.models.visual_bert',
    'transformers.models.vit_mae',
    'transformers.models.vit_msn',
    'transformers.models.vitdet',
    'transformers.models.vitmatte',
    'transformers.models.vitpose',
    'transformers.models.vitpose_backbone',
    'transformers.models.vits',
    'transformers.models.vivit',
    'transformers.models.vjepa2',
    'transformers.models.voxtral',
    'transformers.models.voxtral_realtime',
    'transformers.models.wav2vec2',
    'transformers.models.wav2vec2_bert',
    'transformers.models.wav2vec2_conformer',
    'transformers.models.wav2vec2_phoneme',
    'transformers.models.wav2vec2_with_lm',
    'transformers.models.wavlm',
    'transformers.models.whisper',
    'transformers.models.x_clip',
    'transformers.models.xcodec',
    'transformers.models.xglm',
    'transformers.models.xlm',
    'transformers.models.xlm_roberta',
    'transformers.models.xlm_roberta_xl',
    'transformers.models.xlnet',
    'transformers.models.xlstm',
    'transformers.models.xmod',
    'transformers.models.yolos',
    'transformers.models.yoso',
    'transformers.models.youtu',
    'transformers.models.zamba',
    'transformers.models.zamba2',
    'transformers.models.zoedepth',
    'transformers.optimization',
    'transformers.pipelines',
    'transformers.testing_utils',
    'transformers.tools',
    'transformers.trainer',
    'transformers.trainer_utils',
    'transformers.training_args'
  )

      foreach ($exclusion in $transformersExclusions) {
        $nuitkaArgs += "--nofollow-import-to=$exclusion"
      }
      & $venvPython -m nuitka @nuitkaArgs
      Assert-LastExitCode "Nuitka build"

      if ($CleanBuildDir) {
        $stagedBuildDir = Join-Path $stageDir 'textum.build'
        if (Test-Path -LiteralPath $stagedBuildDir) {
          Write-Log "removing intermediate Nuitka build directory: $stagedBuildDir"
          Remove-Item -LiteralPath $stagedBuildDir -Recurse -Force
        }
      }

      if ($CleanVenvAfterBuild) {
        if (Test-Path -LiteralPath $venvPath) {
          Write-Log "removing build venv before archiving: $venvPath"
          Remove-Item -LiteralPath $venvPath -Recurse -Force
        }
      }

      # verify staged output before creating archive
      $stageDist = Join-Path $stageDir 'textum.dist'
      if (-not (Test-Path -LiteralPath $stageDist -PathType Container)) {
        throw "Expected staged dist folder not found at: $stageDist"
      }

      $builtExe = Join-Path $stageDist 'textum.exe'
      if (-not (Test-Path -LiteralPath $builtExe -PathType Leaf)) {
        throw "Compiled executable not found at: $builtExe"
      }
      Write-Log "Verified executable: $builtExe"

      foreach ($relPath in $requiredResources) {
        $stagedResource = Join-Path $stageDist $relPath
        if (-not (Test-Path -LiteralPath $stagedResource -PathType Leaf)) {
          throw "Required resource missing from staged dist: $stagedResource"
        }
      }

      $platformName = "windows"
      $zipPath = Join-Path $distDir "textum-dist-$platformName-$VERSION.zip"

      # add timestamp suffix if file already exists
      if (Test-Path -LiteralPath $zipPath) {
        $timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
        $zipPath = Join-Path $distDir "textum-dist-$platformName-$VERSION-$timestamp.zip"
        Write-Log "zip file exists, using timestamped name: $zipPath" -Color Yellow
      }

      $tmpZipPath = Join-Path $stageDir "textum-dist-$platformName-$VERSION.tmp.zip"
      Write-Log "creating zip archive: $zipPath"

      # Use .NET compression for reliable large file support (or multi-threaded 7z standard DEFLATE zip when -FastZip is enabled)
      Add-Type -AssemblyName System.IO.Compression.FileSystem
      if ($FastZip) {
        $sevenZip = Get-Command 7z -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1
        if (-not $sevenZip -and (Test-Path -LiteralPath 'C:\Program Files\7-Zip\7z.exe')) {
          $sevenZip = 'C:\Program Files\7-Zip\7z.exe'
        }
        if ($sevenZip) {
          Write-Log "using multi-threaded 7z standard DEFLATE zip (-FastZip): $sevenZip"
          $stageContents = Join-Path $stageDist '*'
          & $sevenZip a -tzip -mm=Deflate -mx=1 -mmt=on -bso1 -bsp0 $tmpZipPath $stageContents
          Assert-LastExitCode "7z zip creation"
        } else {
          Write-Log "7z not found, falling back to .NET fastest zip compression (-FastZip)"
          [System.IO.Compression.ZipFile]::CreateFromDirectory(
            $stageDist,
            $tmpZipPath,
            [System.IO.Compression.CompressionLevel]::Fastest,
            $false
          )
        }
      } else {
        [System.IO.Compression.ZipFile]::CreateFromDirectory($stageDist, $tmpZipPath)
      }

      # verify archive integrity and top-level executable before publishing
      $archive = [System.IO.Compression.ZipFile]::OpenRead($tmpZipPath)
      try {
        if (-not $archive.GetEntry('textum.exe')) {
          throw "Verification failed: textum.exe not found in created zip archive $tmpZipPath"
        }
      } finally {
        $archive.Dispose()
      }

      # publish staged dist folder and archive only after compression and verification succeed
      $distFolder = Join-Path $distDir 'textum.dist'
      if (Test-Path -LiteralPath $distFolder) {
        Remove-Item -LiteralPath $distFolder -Recurse -Force
      }
      Move-Item -LiteralPath $stageDist -Destination $distFolder
      Move-Item -LiteralPath $tmpZipPath -Destination $zipPath
      Write-Log "zip archive created successfully: $zipPath" -Color Green
    } finally {
      if (Test-Path -LiteralPath $stageDir) {
        Remove-Item -LiteralPath $stageDir -Recurse -Force
      }
    }
  } finally {
    Pop-Location
  }

  $buildEnd = Get-Date
  $elapsed = $buildEnd - $buildStart
  Write-Log "build finished at $buildEnd" -Color Green
  Write-Log ("total build time: {0:hh\:mm\:ss\.fff}" -f $elapsed) -Color Cyan
}

# handle no flags - do nothing, just show usage
if (-not $Install -and -not $Build -and -not $Run) {
  Write-Log "Textum build script"
  Write-Log ""
  Write-Log "usage:"
  Write-Log "  .\build_and_run.ps1 -Install    # install python dependencies"
  Write-Log "  .\build_and_run.ps1 -Build      # build executable file under dist/"
  Write-Log "  .\build_and_run.ps1 -Run        # run textum.py in dev env"
}
