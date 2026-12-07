import math
import torch
import sentencepiece as spm
from seq2seq.models import Seq2SeqModel

def decode(model: Seq2SeqModel, src_tokens: torch.Tensor, src_pad_mask: torch.Tensor, max_out_len: int,
           tgt_tokenizer: spm.SentencePieceProcessor, args, device: torch.device):
    """Decodes a sequence without teacher forcing. Works by relying on the model's own predictions, rather than the ground truth (trg_)"""
    batch_size = src_tokens.size(0)
    BOS = tgt_tokenizer.bos_id()
    EOS = tgt_tokenizer.eos_id()
    PAD = tgt_tokenizer.pad_id()
    generated = torch.full((batch_size, 1), BOS, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    # OPTIMIZATION (Task 3): the source sentence does not change during decoding,
    # so we run the encoder ONCE here instead of at every time step inside the loop.
    with torch.no_grad():
        encoder_out = model.encoder(src_tokens, src_pad_mask)
    for t in range(max_out_len):
        # Create target padding mask with correct batch dimension
        max_len = model.decoder.pos_embed.size(1)
        if generated.size(1) > max_len:
            generated = generated[:, :max_len]
        # Ensure trg_pad_mask has shape (batch_size, seq_len)
        trg_pad_mask = (generated == PAD).unsqueeze(1).unsqueeze(2)  # (batch_size, 1, 1, seq_len)
        # Forward pass: use only the generated tokens so far
        output = model.decoder(encoder_out, src_pad_mask, generated, trg_pad_mask).to(device)
        # Get the logits for the last time step
        next_token_logits = output[:, -1, :]  # last time step
        next_tokens = next_token_logits.argmax(dim=-1, keepdim=True)  # greedy

        # Append next token to each sequence
        generated = torch.cat([generated, next_tokens], dim=1)

        # Mark sequences as finished if EOS is generated
        finished = finished | (next_tokens.squeeze(1) == EOS)
        if finished.all():
            break
    # Remove initial BOS token and anything after EOS
    predicted_tokens = []
    for seq in generated[:, 1:].tolist():
        if EOS in seq:
            idx = seq.index(EOS)
            seq = seq[:idx+1]
        predicted_tokens.append(seq)
    return predicted_tokens

def length_penalty(length: int, alpha: float) -> float:
    """Task 4.1: GNMT length penalty lp(Y) = ((5 + |Y|) / 6) ** alpha.
    alpha = 0 gives lp = 1, i.e. no length normalization."""
    return ((5.0 + length) / 6.0) ** alpha


def normalized_score(seq: torch.Tensor, log_prob: float, alpha: float) -> float:
    """Task 4.1: score(Y, X) = log P(Y|X) / lp(Y). |Y| = generated tokens (without BOS)."""
    return log_prob / length_penalty(seq.size(1) - 1, alpha)


def beam_search_decode(model: Seq2SeqModel, src_tokens: torch.Tensor, src_pad_mask: torch.Tensor, max_out_len: int,
                       tgt_tokenizer: spm.SentencePieceProcessor, args, device: torch.device, beam_size: int = 5, alpha: float = 0.7,
                       pruning: str = "none", rp: float = 0.6, mc: int = 2):
    """Beam Search decoding compatible with Transformer-based Seq2Seq models.

    pruning = "none"     : standard beam search (original behaviour)
    pruning = "relative" : Task 4.2, relative threshold pruning (Freitag & Al-Onaizan 2017, Sec. 4)
    pruning = "maxcand"  : Task 4.2, maximum candidates per node (Freitag & Al-Onaizan 2017, Sec. 4)
    Use the wrapper functions below to call the two pruning variants.
    """
    model.eval()
    BOS, EOS, PAD = tgt_tokenizer.bos_id(), tgt_tokenizer.eos_id(), tgt_tokenizer.pad_id()
    # OPTIMIZATION (Task 3): encode the source once, reuse it for every hypothesis and time step.
    with torch.no_grad():
        encoder_out = model.encoder(src_tokens, src_pad_mask)
    # Task 4.2 (max candidates per node): each hypothesis may contribute at most mc children
    n_children = min(mc, beam_size) if pruning == "maxcand" else beam_size
    # __QUESTION 1: what does this line set up and why is the beam represented this way?
    beams = [(torch.tensor([[BOS]], device=device), 0.0)]
    for _ in range(max_out_len):
        new_beams = []
        for seq, score in beams:
            if seq[0, -1].item() == EOS:
                new_beams.append((seq, score))
                continue
            with torch.no_grad():
                max_len = model.decoder.pos_embed.size(1)
                if seq.size(1) > max_len:
                    seq = seq[:, :max_len]
                # __QUESTION 2: Why do we need to create trg_pad_mask here and how does it affect the model's predictions?
                trg_pad_mask = (seq == PAD)[:, None, None, :]
                logits = model.decoder(encoder_out, src_pad_mask, seq, trg_pad_mask)[:, -1, :]
                # __QUESTION 3: Explain the purpose of applying log_softmax and selecting top-k tokens here.
                log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
                topk_log_probs, topk_ids = log_probs.topk(n_children, dim=-1)

            for k in range(n_children):
                # __QUESTION 4: explain the tensor shapes and the logic when creating new_seq and new_score below. Is any broadcasting or indexing issue possible?
                new_seq = torch.cat([seq, topk_ids[:, k].unsqueeze(0)], dim=1)
                new_score = score + topk_log_probs[:, k].item()
                new_beams.append((new_seq, new_score))

        # Task 4.1: rank hypotheses by the length-normalized score instead of the raw log-probability
        beams = sorted(new_beams, key=lambda x: normalized_score(x[0], x[1], alpha), reverse=True)[:beam_size]

        # Task 4.2 (relative threshold pruning): drop hypotheses whose probability is below
        # rp * (probability of the best hypothesis), i.e. in log space: score <= best + log(rp)
        if pruning == "relative":
            best = normalized_score(beams[0][0], beams[0][1], alpha)
            threshold = best + math.log(rp)
            beams = [b for b in beams if normalized_score(b[0], b[1], alpha) > threshold]

        # __QUESTION 5: Why do we check for EOS here and what does it imply for beam search?
        if all(seq[0, -1].item() == EOS for seq, _ in beams):
            break
    best_seq, _ = max(beams, key=lambda x: normalized_score(x[0], x[1], alpha))
    # __QUESTION 6: What is returned, and why are we squeezing, converting to list and wrapping in another list here?
    return [best_seq.squeeze(0).tolist()]


def beam_search_decode_relative(model, src_tokens, src_pad_mask, max_out_len, tgt_tokenizer, args, device,
                                beam_size: int = 5, alpha: float = 0.0, rp: float = 0.6):
    """Task 4.2, strategy 1: beam search with relative threshold pruning."""
    return beam_search_decode(model, src_tokens, src_pad_mask, max_out_len, tgt_tokenizer, args, device,
                              beam_size=beam_size, alpha=alpha, pruning="relative", rp=rp)


def beam_search_decode_maxcand(model, src_tokens, src_pad_mask, max_out_len, tgt_tokenizer, args, device,
                               beam_size: int = 5, alpha: float = 0.0, mc: int = 2):
    """Task 4.2, strategy 2: beam search with maximum candidates per node."""
    return beam_search_decode(model, src_tokens, src_pad_mask, max_out_len, tgt_tokenizer, args, device,
                              beam_size=beam_size, alpha=alpha, pruning="maxcand", mc=mc)
