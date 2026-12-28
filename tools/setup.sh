set -e
mkdir -p ~/bv && cd ~/bv
git clone -q https://github.com/mtkresearch/BreezyVoice repo && git -C repo checkout -q d592c9d3e8927a0f53f68616387060dcd32a05ea
uv python install 3.10 && uv venv -q -p 3.10 v
uv pip install -q -p v torch==2.3.1 torchaudio==2.3.1 conformer==0.3.2 diffusers==0.32.0 transformers==4.46.3 'huggingface_hub<0.30' hydra-core==1.3.2 HyperPyYAML==1.2.2 'ruamel.yaml<0.18' inflect==7.3.1 librosa==0.10.2 lightning==2.2.4 matplotlib==3.7.5 omegaconf==2.3.0 onnxruntime==1.18.1 'numpy<2' soundfile==0.12.1 WeTextProcessing==1.0.3 opencc-python-reimplemented g2pw rich wget gdown pyarrow networkx==3.1 'setuptools<75' pandas
uv pip install -q -p v --no-build-isolation openai-whisper==20231117
v/bin/python -c "from huggingface_hub import snapshot_download as d; d('MediaTek-Research/BreezyVoice',local_dir='model',ignore_patterns=['flow.decoder*','flow.encoder*'])"
ffmpeg -v error -y -ss 1.05 -to 9.10 -i repo/data/example.wav p8.wav
