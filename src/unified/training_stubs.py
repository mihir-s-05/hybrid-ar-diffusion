"""
Training skeletons for AR LM, PRM head, and diffusion masked-span denoiser.

These are lightweight examples; provide your own dataloaders/optimizers.
"""

from typing import Iterable

import torch


def train_ar_stub(model, dataloader: Iterable, optimizer, scheduler=None, device="cuda"):
    model.train()
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()
        optimizer.zero_grad()


def train_prm_stub(model, dataloader: Iterable, optimizer, scheduler=None, device="cuda"):
    model.train()
    bce = torch.nn.BCEWithLogitsLoss()
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].float().to(device)
        logits = model(input_ids=input_ids).logits
        loss = bce(logits.view(-1), labels.view(-1))
        loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()
        optimizer.zero_grad()


def train_diffusion_stub(model, dataloader: Iterable, optimizer, scheduler=None, device="cuda"):
    """
    Masked-span denoising objective placeholder.
    """
    model.train()
    ce = torch.nn.CrossEntropyLoss(ignore_index=-100)
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        loss = ce(logits.view(-1, logits.size(-1)), labels.view(-1))
        loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()
        optimizer.zero_grad()

