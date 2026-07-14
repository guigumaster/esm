#!/usr/bin/env python3
"""
ESM-2 Fine-tuning Script
=========================
对ESM-2蛋白质语言模型进行Masked Language Model (MLM)任务的微调
包含完整的训练循环、优化器、损失函数、反向传播和参数更新
"""

import os
import sys
import math
import random
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.functional import cross_entropy
from torch.cuda.amp import autocast, GradScaler

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 导入ESM模块
try:
    import esm
    from esm.data import FastaBatchedDataset, Alphabet
except ImportError:
    logger.error("请先安装esm包: pip install fair-esm")
    sys.exit(1)


class ProteinMLMDataset(Dataset):
    """
    蛋白质序列数据集，用于Masked Language Model预训练任务
    """
    
    def __init__(
        self,
        sequences: List[Tuple[str, str]],
        alphabet: Alphabet,
        max_length: int = 512,
        mask_ratio: float = 0.15
    ):
        """
        Args:
            sequences: 序列列表，每个元素是 (protein_id, sequence) 元组
            alphabet: ESM的字符集
            max_length: 最大序列长度
            mask_ratio: 掩码比例
        """
        self.sequences = sequences
        self.alphabet = alphabet
        self.max_length = max_length
        self.mask_ratio = mask_ratio
        self.batch_converter = alphabet.get_batch_converter()
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        protein_id, sequence = self.sequences[idx]
        
        # 截断序列
        if len(sequence) > self.max_length - 2:  # 减去BOS和EOS token
            sequence = sequence[:self.max_length - 2]
        
        return (protein_id, sequence)


class MLMDataCollator:
    """
    数据整理器，用于创建MLM训练的输入和标签
    """
    
    def __init__(self, alphabet: Alphabet, mask_ratio: float = 0.15):
        self.alphabet = alphabet
        self.mask_ratio = mask_ratio
        self.batch_converter = alphabet.get_batch_converter()
        
    def __call__(self, batch: List[Tuple[str, str]]):
        """
        处理一个batch的数据，创建MLM任务所需的输入
        
        Returns:
            input_tokens: 输入token ids（部分被mask）
            target_tokens: 目标token ids（原始序列）
            attention_mask: 注意力mask
            masked_positions: 被mask的位置
        """
        # 转换序列为tokens
        _, _, tokens = self.batch_converter(batch)
        
        # 创建输入和标签
        input_tokens = tokens.clone()
        target_tokens = tokens.clone()
        
        # 创建mask（不mask padding, BOS, EOS）
        masked_positions = torch.zeros_like(tokens, dtype=torch.bool)
        
        for i in range(tokens.size(0)):
            # 找到有效序列长度（排除padding）
            valid_mask = (tokens[i] != self.alphabet.padding_idx)
            valid_indices = torch.where(valid_mask)[0]
            
            # 排除BOS (位置0) 和可能的EOS
            if len(valid_indices) > 2:
                # 随机选择要mask的位置
                valid_len = len(valid_indices) - 2  # 排除BOS和EOS
                num_mask = max(1, int(valid_len * self.mask_ratio))
                
                # 从有效位置中随机选择（排除BOS）
                candidates = valid_indices[1:-1]  # 排除第一个(BOS)和最后一个(EOS)
                if len(candidates) > 0:
                    mask_indices = candidates[torch.randperm(len(candidates))[:num_mask]]
                    masked_positions[i, mask_indices] = True
                    
                    # 对选中的位置进行mask
                    for idx in mask_indices:
                        # 80%概率替换为<MASK>
                        if random.random() < 0.8:
                            input_tokens[i, idx] = self.alphabet.mask_idx
                        # 10%概率替换为随机token
                        elif random.random() < 0.5:
                            # 随机选择一个氨基酸（排除特殊token）
                            input_tokens[i, idx] = random.randint(
                                self.alphabet.prepend_bos + 1,  # 排除BOS
                                len(self.alphabet.all_toks) - self.alphabet.append_eos - 1  # 排除EOS和padding
                            )
                        # 10%概率保持不变
        
        # 创建attention mask
        attention_mask = (tokens != self.alphabet.padding_idx).long()
        
        return {
            'input_tokens': input_tokens,
            'target_tokens': target_tokens,
            'attention_mask': attention_mask,
            'masked_positions': masked_positions
        }


class ESM2ForMLM(nn.Module):
    """
    ESM-2模型用于Masked Language Model任务
    """
    
    def __init__(self, model: nn.Module, alphabet: Alphabet):
        super().__init__()
        self.esm2 = model
        self.alphabet = alphabet
        self.vocab_size = len(alphabet.all_toks)
        
        # LM head: 将隐藏状态映射到词表大小
        self.lm_head = nn.Linear(
            model.embed_dim,
            self.vocab_size,
            bias=True
        )
        
        # 初始化LM head
        nn.init.xavier_uniform_(self.lm_head.weight)
        nn.init.zeros_(self.lm_head.bias)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ):
        """
        前向传播
        
        Args:
            input_ids: 输入token ids [batch_size, seq_len]
            attention_mask: 注意力mask [batch_size, seq_len]
        
        Returns:
            logits: 预测的logits [batch_size, seq_len, vocab_size]
        """
        # 获取ESM-2的输出
        outputs = self.esm2(
            input_ids,
            repr_layers=[len(self.esm2.layers)],  # 获取最后一层
            return_contacts=False
        )
        
        # 获取最后一层的表示
        hidden_states = outputs['representations'][len(self.esm2.layers)]
        
        # 通过LM head预测
        logits = self.lm_head(hidden_states)
        
        return logits


def load_fasta_sequences(fasta_path: str) -> List[Tuple[str, str]]:
    """
    加载FASTA文件中的序列
    
    Args:
        fasta_path: FASTA文件路径
    
    Returns:
        序列列表，每个元素是 (protein_id, sequence) 元组
    """
    sequences = []
    with open(fasta_path, 'r') as f:
        protein_id = None
        sequence_lines = []
        
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                # 保存上一个序列
                if protein_id is not None and sequence_lines:
                    sequences.append((protein_id, ''.join(sequence_lines)))
                # 开始新序列
                protein_id = line[1:].split()[0]  # 取第一个字段作为ID
                sequence_lines = []
            else:
                sequence_lines.append(line)
        
        # 保存最后一个序列
        if protein_id is not None and sequence_lines:
            sequences.append((protein_id, ''.join(sequence_lines)))
    
    return sequences


def compute_mlm_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masked_positions: torch.Tensor,
    alphabet: Alphabet
) -> torch.Tensor:
    """
    计算MLM损失
    
    Args:
        logits: 模型输出的logits [batch_size, seq_len, vocab_size]
        targets: 目标token ids [batch_size, seq_len]
        masked_positions: 被mask的位置 [batch_size, seq_len]
        alphabet: ESM的字符集
    
    Returns:
        损失值
    """
    # 只计算被mask位置的损失
    batch_size, seq_len, vocab_size = logits.shape
    
    # 扁平化
    logits_flat = logits.view(-1, vocab_size)
    targets_flat = targets.view(-1)
    masked_flat = masked_positions.view(-1)
    
    # 只选择被mask的位置
    if masked_flat.sum() > 0:
        loss = cross_entropy(
            logits_flat[masked_flat],
            targets_flat[masked_flat],
            ignore_index=alphabet.padding_idx
        )
    else:
        # 如果没有mask位置，返回0损失
        loss = torch.tensor(0.0, device=logits.device)
    
    return loss


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler._LRScheduler,
    alphabet: Alphabet,
    device: torch.device,
    grad_scaler: Optional[GradScaler] = None,
    accumulation_steps: int = 1,
    max_grad_norm: float = 1.0
) -> Dict[str, float]:
    """
    训练一个epoch
    
    Args:
        model: 模型
        dataloader: 数据加载器
        optimizer: 优化器
        scheduler: 学习率调度器
        alphabet: ESM的字符集
        device: 设备
        grad_scaler: 混合精度训练的梯度缩放器
        accumulation_steps: 梯度累积步数
        max_grad_norm: 最大梯度范数
    
    Returns:
        训练指标字典
    """
    model.train()
    total_loss = 0.0
    total_tokens = 0
    correct_predictions = 0
    total_masked = 0
    
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(dataloader):
        # 移动数据到设备
        input_tokens = batch['input_tokens'].to(device)
        target_tokens = batch['target_tokens'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        masked_positions = batch['masked_positions'].to(device)
        
        # 前向传播（混合精度）
        with autocast(enabled=grad_scaler is not None):
            logits = model(input_tokens, attention_mask)
            loss = compute_mlm_loss(logits, target_tokens, masked_positions, alphabet)
            loss = loss / accumulation_steps  # 梯度累积
        
        # 反向传播
        if grad_scaler is not None:
            grad_scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # 梯度累积
        if (batch_idx + 1) % accumulation_steps == 0:
            # 梯度裁剪
            if grad_scaler is not None:
                grad_scaler.unscale_(optimizer)
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            # 参数更新
            if grad_scaler is not None:
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                optimizer.step()
            
            optimizer.zero_grad()
            scheduler.step()
        
        # 统计
        total_loss += loss.item() * accumulation_steps
        
        # 计算准确率（仅在mask位置）
        with torch.no_grad():
            predictions = logits.argmax(dim=-1)
            if masked_positions.sum() > 0:
                correct = (predictions[masked_positions] == target_tokens[masked_positions]).sum().item()
                correct_predictions += correct
                total_masked += masked_positions.sum().item()
    
    # 处理最后未完成的梯度累积
    if (batch_idx + 1) % accumulation_steps != 0:
        if grad_scaler is not None:
            grad_scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        if grad_scaler is not None:
            grad_scaler.step(optimizer)
            grad_scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct_predictions / total_masked if total_masked > 0 else 0.0
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'total_masked': total_masked
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    alphabet: Alphabet,
    device: torch.device
) -> Dict[str, float]:
    """
    评估模型
    
    Args:
        model: 模型
        dataloader: 数据加载器
        alphabet: ESM的字符集
        device: 设备
    
    Returns:
        评估指标字典
    """
    model.eval()
    total_loss = 0.0
    correct_predictions = 0
    total_masked = 0
    
    for batch in dataloader:
        input_tokens = batch['input_tokens'].to(device)
        target_tokens = batch['target_tokens'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        masked_positions = batch['masked_positions'].to(device)
        
        # 前向传播
        logits = model(input_tokens, attention_mask)
        loss = compute_mlm_loss(logits, target_tokens, masked_positions, alphabet)
        
        total_loss += loss.item()
        
        # 计算准确率
        predictions = logits.argmax(dim=-1)
        if masked_positions.sum() > 0:
            correct = (predictions[masked_positions] == target_tokens[masked_positions]).sum().item()
            correct_predictions += correct
            total_masked += masked_positions.sum().item()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct_predictions / total_masked if total_masked > 0 else 0.0
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'total_masked': total_masked
    }


def predict_masked_tokens(
    model: nn.Module,
    sequences: List[Tuple[str, str]],
    alphabet: Alphabet,
    device: torch.device,
    num_predictions: int = 5
) -> List[Dict]:
    """
    预测被mask的氨基酸
    
    Args:
        model: 模型
        sequences: 序列列表
        alphabet: ESM的字符集
        device: 设备
        num_predictions: 每个位置预测的top-k
    
    Returns:
        预测结果列表
    """
    model.eval()
    results = []
    
    batch_converter = alphabet.get_batch_converter()
    
    for protein_id, sequence in sequences:
        # 截断序列
        if len(sequence) > 510:
            sequence = sequence[:510]
        
        # 创建batch
        batch = [(protein_id, sequence)]
        _, _, tokens = batch_converter(batch)
        
        # 随机mask一些位置
        masked_positions = []
        input_tokens = tokens.clone()
        
        # 排除BOS和EOS，随机选择位置
        valid_indices = list(range(1, len(sequence) + 1))
        num_mask = max(1, int(len(valid_indices) * 0.15))
        mask_indices = random.sample(valid_indices, num_mask)
        
        for idx in mask_indices:
            input_tokens[0, idx] = alphabet.mask_idx
            masked_positions.append(idx - 1)  # 转换为0-based
        
        # 移动到设备
        input_tokens = input_tokens.to(device)
        
        # 预测
        logits = model(input_tokens)
        
        # 获取top-k预测
        predictions = []
        for pos in masked_positions:
            pos_logits = logits[0, pos + 1, :]  # +1因为BOS token
            top_k = torch.topk(pos_logits, k=num_predictions)
            
            top_k_tokens = [alphabet.get_tok(idx.item()) for idx in top_k.indices]
            top_k_probs = torch.softmax(top_k.values, dim=0).tolist()
            
            predictions.append({
                'position': pos,
                'original': sequence[pos],
                'top_predictions': list(zip(top_k_tokens, top_k_probs))
            })
        
        results.append({
            'protein_id': protein_id,
            'sequence_length': len(sequence),
            'predictions': predictions
        })
    
    return results


def main():
    """主函数"""
    # 配置参数
    config = {
        # 数据配置 - 使用完整数据集 P62593.fasta (5397条序列)
        'train_fasta': 'data/P62593.fasta',
        'val_fasta': 'data/few_proteins.fasta',
        'max_length': 512,
        'mask_ratio': 0.15,
        'train_split': 0.9,  # 90%训练，10%验证
        
        # 模型配置
        'model_name': 'esm2_t33_650M_UR50D',
        'model_path': 'models/esm2_t33_650M_UR50D',  # 本地模型路径
        
        # 训练配置
        'batch_size': 4,
        'num_epochs': 5,
        'learning_rate': 1e-5,
        'weight_decay': 0.01,
        'warmup_steps': 500,
        'max_grad_norm': 1.0,
        'accumulation_steps': 2,
        
        # 其他配置
        'seed': 42,
        'output_dir': 'outputs/esm2_finetuned',
        'checkpoint_dir': 'checkpoints/esm2_finetuned',
        'use_amp': True,  # 混合精度训练
    }
    
    # 设置随机种子
    random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])
    
    # 创建输出目录
    Path(config['output_dir']).mkdir(parents=True, exist_ok=True)
    Path(config['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    # 加载模型
    logger.info(f"加载模型: {config['model_name']}")
    
    # 优先尝试从本地加载
    model_path = Path(config['model_path'])
    if model_path.exists():
        logger.info(f"从本地路径加载模型: {model_path}")
        try:
            from transformers import AutoModel, AutoTokenizer
            # 使用HuggingFace transformers加载本地模型
            hf_model = AutoModel.from_pretrained(str(model_path))
            hf_tokenizer = AutoTokenizer.from_pretrained(str(model_path))
            logger.info("成功从HuggingFace格式加载模型")
            # 如果HF加载失败，回退到ESM官方加载
        except Exception as e:
            logger.warning(f"HuggingFace加载失败: {e}，尝试使用ESM官方加载")
    
    # 使用ESM官方方式加载
    try:
        base_model, alphabet = esm.pretrained.load_model_and_alphabet(config['model_name'])
        logger.info("使用ESM官方方式加载模型成功")
    except Exception as e:
        logger.error(f"加载模型失败: {e}")
        sys.exit(1)
    
    # 创建MLM模型
    model = ESM2ForMLM(base_model, alphabet)
    model = model.to(device)
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型总参数量: {total_params:,}")
    logger.info(f"可训练参数量: {trainable_params:,}")
    
    # 加载数据
    logger.info("加载完整数据集...")
    all_sequences = load_fasta_sequences(config['train_fasta'])
    logger.info(f"总序列数: {len(all_sequences)}")
    
    # 分割训练集和验证集
    random.shuffle(all_sequences)
    split_idx = int(len(all_sequences) * config['train_split'])
    train_sequences = all_sequences[:split_idx]
    val_sequences = all_sequences[split_idx:]
    
    logger.info(f"训练序列数: {len(train_sequences)}")
    logger.info(f"验证序列数: {len(val_sequences)}")
    
    # 创建数据集和数据加载器
    train_dataset = ProteinMLMDataset(
        train_sequences,
        alphabet,
        max_length=config['max_length'],
        mask_ratio=config['mask_ratio']
    )
    
    val_dataset = ProteinMLMDataset(
        val_sequences,
        alphabet,
        max_length=config['max_length'],
        mask_ratio=config['mask_ratio']
    )
    
    # 数据整理器
    collator = MLMDataCollator(alphabet, mask_ratio=config['mask_ratio'])
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=True
    )
    
    # 优化器和学习率调度器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay'],
        betas=(0.9, 0.999),
        eps=1e-8
    )
    
    # 线性预热 + 余弦衰减
    total_steps = len(train_loader) * config['num_epochs']
    warmup_steps = config['warmup_steps']
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return current_step / warmup_steps
        else:
            progress = (current_step - warmup_steps) / (total_steps - warmup_steps)
            return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # 混合精度训练
    grad_scaler = GradScaler() if config['use_amp'] and device.type == 'cuda' else None
    
    # 训练循环
    logger.info("=" * 60)
    logger.info("开始训练")
    logger.info("=" * 60)
    
    best_val_loss = float('inf')
    train_history = []
    val_history = []
    
    for epoch in range(config['num_epochs']):
        logger.info(f"\nEpoch {epoch + 1}/{config['num_epochs']}")
        logger.info("-" * 60)
        
        # 训练
        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            alphabet,
            device,
            grad_scaler,
            accumulation_steps=config['accumulation_steps'],
            max_grad_norm=config['max_grad_norm']
        )
        
        # 验证
        val_metrics = evaluate(model, val_loader, alphabet, device)
        
        # 记录历史
        train_history.append(train_metrics)
        val_history.append(val_metrics)
        
        # 打印指标
        logger.info(f"训练损失: {train_metrics['loss']:.4f} | "
                   f"训练准确率: {train_metrics['accuracy']*100:.2f}%")
        logger.info(f"验证损失: {val_metrics['loss']:.4f} | "
                   f"验证准确率: {val_metrics['accuracy']*100:.2f}%")
        logger.info(f"学习率: {optimizer.param_groups[0]['lr']:.6f}")
        
        # 保存最佳模型
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            checkpoint_path = Path(config['checkpoint_dir']) / 'best_model.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_metrics['loss'],
                'config': config
            }, checkpoint_path)
            logger.info(f"保存最佳模型到 {checkpoint_path}")
    
    # 保存最终模型
    final_checkpoint_path = Path(config['checkpoint_dir']) / 'final_model.pt'
    torch.save({
        'epoch': config['num_epochs'],
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_history': train_history,
        'val_history': val_history,
        'config': config
    }, final_checkpoint_path)
    logger.info(f"保存最终模型到 {final_checkpoint_path}")
    
    # 预测任务
    logger.info("\n" + "=" * 60)
    logger.info("开始预测任务")
    logger.info("=" * 60)
    
    # 加载最佳模型进行预测
    checkpoint = torch.load(final_checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # 预测
    predictions = predict_masked_tokens(
        model,
        val_sequences[:3],  # 预测前3个序列
        alphabet,
        device,
        num_predictions=5
    )
    
    # 保存预测结果
    import json
    predictions_path = Path(config['output_dir']) / 'predictions.json'
    with open(predictions_path, 'w') as f:
        json.dump(predictions, f, indent=2)
    logger.info(f"预测结果保存到 {predictions_path}")
    
    # 计算最终指标
    final_metrics = {
        'train_loss': train_history[-1]['loss'],
        'train_accuracy': train_history[-1]['accuracy'],
        'val_loss': val_history[-1]['loss'],
        'val_accuracy': val_history[-1]['accuracy'],
        'best_val_loss': best_val_loss,
        'total_epochs': config['num_epochs'],
        'total_params': total_params,
        'trainable_params': trainable_params,
    }
    
    # 保存训练历史
    history_path = Path(config['output_dir']) / 'training_history.json'
    with open(history_path, 'w') as f:
        json.dump({
            'train_history': train_history,
            'val_history': val_history,
            'final_metrics': final_metrics
        }, f, indent=2)
    logger.info(f"训练历史保存到 {history_path}")
    
    logger.info("\n" + "=" * 60)
    logger.info("训练完成!")
    logger.info("=" * 60)
    logger.info(f"最终训练损失: {final_metrics['train_loss']:.4f}")
    logger.info(f"最终训练准确率: {final_metrics['train_accuracy']*100:.2f}%")
    logger.info(f"最终验证损失: {final_metrics['val_loss']:.4f}")
    logger.info(f"最终验证准确率: {final_metrics['val_accuracy']*100:.2f}%")
    
    return final_metrics


if __name__ == '__main__':
    main()