from hashlib import sha256
import json
from pathlib import Path
import random
from urllib.request import urlopen


def digest(text):
    return sha256(text.encode()).hexdigest()


def main():
    root = Path('.cache/research-v2')
    root.mkdir(exist_ok=True, parents=True)
    quality = root / 'quality-train.jsonl'
    if not quality.exists():
        url = 'https://raw.githubusercontent.com/nyu-mll/quality/f84977c40dbfef70c9cab48037b7becfc8e45f73/data/v1.0.1/QuALITY.v1.0.1.htmlstripped.train'
        with urlopen(url, timeout=60) as response:
            quality.write_bytes(response.read())
    evaluation = {json.loads(line)['docid'] for line in (root / 'full-manifest.jsonl').open()}
    training, development = [], []
    seen = set()

    def add(document, question, answer, article, origin):
        document_id = digest(document)
        if document_id in evaluation or (document_id, question) in seen:
            return
        seen.add((document_id, question))
        row = dict(doc=document, question=question, answer=answer, article=article,
                   origin=origin, docid=document_id)
        destination = development if int(digest(article)[:8], 16) % 10 == 0 else training
        destination.append(row)

    for article in json.loads(Path('.cache/squad/train-v1.1.json').read_text())['data']:
        for paragraph in article['paragraphs']:
            qa = paragraph['qas'][0]
            add(paragraph['context'], qa['question'] + ' Give only the short answer.',
                qa['answers'][0]['text'], article['title'], 'squad-train')
    for line in quality.open():
        article = json.loads(line)
        for qa in article['questions'][:2]:
            options = '\n'.join(f'{letter}. {answer}' for letter, answer in zip('ABCD', qa['options']))
            add(article['article'], qa['question'] + '\n' + options + '\nGive only the letter A, B, C or D.',
                'ABCD'[int(qa['gold_label']) - 1], article['article_id'], 'quality-train')
    for split, rows in [('train', training), ('dev', development)]:
        random.Random(20261212).shuffle(rows)
        (root / (split + '.jsonl')).write_text(''.join(json.dumps(row) + '\n' for row in rows))
    record = dict(train=len(training), dev=len(development),
                  train_documents=len({r['docid'] for r in training}),
                  dev_documents=len({r['docid'] for r in development}),
                  quality_sha256=sha256(quality.read_bytes()).hexdigest(),
                  seed=20261212, benchmark_exact_document_overlap=0)
    (root / 'training-data.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
