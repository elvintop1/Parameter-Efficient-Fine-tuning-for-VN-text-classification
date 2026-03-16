PYTHON ?= python

install:
	$(PYTHON) -m pip install -r requirements.txt

install-phobert:
	$(PYTHON) -m pip install -r requirements-phobert.txt

train:
	$(PYTHON) scripts/train.py --config configs/phobert_lora.yaml

eval:
	$(PYTHON) scripts/evaluate.py --experiment-dir outputs/phobert_lora_vn_textcls

predict:
	$(PYTHON) scripts/predict.py --experiment-dir outputs/phobert_lora_vn_textcls --text "Dịch vụ ở đây rất tốt"

rank-sweep:
	$(PYTHON) scripts/run_rank_sweep.py --config configs/phobert_lora.yaml --ranks 4 8 16 32
