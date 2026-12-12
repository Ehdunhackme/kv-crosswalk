"""Generated training-only identifiers, separate from RULER examples and seeds."""

import random
import string
import uuid

from speculative_encoding import prompts


def example(runner, step, seed_offset=0):
    rng = random.Random(20261214 + seed_offset + step)
    target_length = (512, 2048, 8192)[(step // 4) % 3]
    entries = []
    labels = set()
    header = 'This registry records item labels and their exact access codes.\n'
    while True:
        label = ''.join(rng.choices(string.ascii_uppercase, k=7))
        if label in labels:
            continue
        labels.add(label)
        if step % 3:
            value = str(uuid.UUID(int=rng.getrandbits(128)))
        else:
            value = ''.join(rng.choices(string.ascii_uppercase + string.digits, k=18))
        entries.append((label, value))
        if len(entries) % 8 == 0:
            text = header + '\n'.join(f'Item {name}: access code {code}.' for name, code in entries)
            if len(runner.tt.encode(text, add_special_tokens=False)) >= target_length:
                break
    # Keep the chosen fact intact; the length is a target, not a truncation cap.
    chosen = entries[(0, len(entries) // 2, len(entries) - 1)[(step // 12) % 3]]
    question = f'What is the access code for item {chosen[0]}? Reply with the exact code and nothing else.'
    rendered = prompts.render_question(runner.tt, question, model=runner.target_name,
                                        metric='free', max_tokens=128, sampling={'temperature': 0.0})
    sequence = list(rendered.after_ids) + runner.tt.encode(chosen[1], add_special_tokens=False)
    sequence.append(runner.tt.eos_token_id)
    return text, sequence, max(0, len(rendered.after_ids) - 12)
