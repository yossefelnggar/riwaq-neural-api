# -*- coding: utf-8 -*-
"""Builds the frozen index shipped with the deployment (run locally, commit the two files)."""
import json
import numpy as np
import app

docs = app.load_corpus()
eng = app.Engine(docs)
np.savez_compressed('index.npz',
                    X=eng.index.X.astype(np.float16), idf=eng.index.idf.astype(np.float16),
                    W1=eng.enc.W1.astype(np.float16), b1=eng.enc.b1.astype(np.float16),
                    W2=eng.enc.W2.astype(np.float16), b2=eng.enc.b2.astype(np.float16),
                    P=eng.P.astype(np.float16))
json.dump({'vocab': list(eng.index.vocab.keys()), 'passages': eng.index.passages, 'docs': docs},
          open('index_meta.json', 'w', encoding='utf-8'), ensure_ascii=False)
print('built', len(docs), 'docs,', len(eng.index.passages), 'passages')
