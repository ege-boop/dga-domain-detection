"""Classify domains as DGA (malware-generated) or legit.

Usage:
    python predict.py example.com xzjbyptwgkrxsonvsuohtcdeakj.ru
    python predict.py --file domains.txt          # one domain/host per line
The first run trains a model on data/ and caches it in models/ (use --retrain to rebuild it).
"""
import argparse

from dga.inference import classify, load_or_train


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('domains', nargs='*', help='domains or hostnames to classify')
    p.add_argument('--file', help='text file with one domain per line')
    p.add_argument('--data-home', default='data')
    p.add_argument('--retrain', action='store_true')
    a = p.parse_args()

    hosts = list(a.domains)
    if a.file:
        hosts += [l.strip() for l in open(a.file) if l.strip()]
    if not hosts:
        p.error('give at least one domain or --file')
    model = load_or_train(a.data_home, a.retrain)
    print(classify(model, hosts, a.data_home).to_string())


if __name__ == '__main__':
    main()
