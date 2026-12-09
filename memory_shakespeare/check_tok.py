try:
    import tiktoken
    enc = tiktoken.get_encoding('gpt2')
    print('tiktoken ok', enc.n_vocab)
    print([enc.decode([i]) for i in enc.encode(' January Monday')])
except Exception as e:
    print('tiktoken missing:', type(e).__name__, str(e)[:120])
try:
    import transformers
    print('transformers', transformers.__version__)
except Exception as e:
    print('transformers missing')
