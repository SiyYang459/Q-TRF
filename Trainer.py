from models.qtrf_model_4modal import QTRF_Model_4Modal
from trainers.qtrf_trainer import QTRFTrainer

model = QTRF_Model_4Modal(
    bert_model='/data/lyz/model/bert-base-chinese',
    fea_dim=128,
    dropout=0.5,
    modality_dropout=0.1,
    tau=1.0
)

trainer = QTRFTrainer(
    model=model,
    device=device,
    lr=1e-4,
    dataloaders=dataloaders,
    writer=writer,
    epoches=40,
    epoch_stop=5,
    save_param_path='./checkpoints',
    model_name='qtrf_4modal'
)

trainer.train()
