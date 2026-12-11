"""Write ../references.bib from the Crossref records in tools/doi_meta_all.json plus hand-written entries.

Usage: python tools/make_bib.py

Every DOI was checked against Crossref and doi.org (title, first author and year compared with the
intended paper). Entries without a DOI (JMLR, NeurIPS, book chapters, arXiv-only papers) are in MANUAL.
"""
import json, re, sys

import os
HERE = os.path.dirname(os.path.abspath(__file__))
META = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'doi_meta_all.json')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'references.bib')
data = json.load(open(META))
dois, meta = data['dois'], data['meta']

SKIP = {'kakhbod2018dynamicssrn', 'bosshardt2026rebalancers', 'celebi2021speed', 'kakhbod2018otc'}          # earlier SSRN title differs; not shown to be the GEB paper
YEAR_FIX = {'bailey2017probability': 2017}  # J. Computational Finance 20(4) is the 2017 issue

PROPER = {'bitcoin', 'cryptocurrency', 'fed', "fed's", 'fed’s', 'polymarket', 'tether', 'bayesian', 'roc',
          'garch', 'cusum', 'rnn', 'u.s.', 'us', 'wall', 'street', 'journal', 'catboost', 'xgboost', 'lightgbm',
          'optuna', 'ai', 'llms', 'llm', 'gpt', 'bert', 'nolbert', 'storieslm', 'otc', 'gse', 'fomc', 'ml'}

NAME_FIX = {'M.Hashem Pesaran': 'M. Hashem Pesaran', 'Hans R. Kunsch': 'Hans R. K{\\"u}nsch',
            'Piotr Dollar': "Piotr Doll{\\'a}r", 'Bart van Merrienboer': 'Bart van Merri{\\"e}nboer',
            'Caglar Gulcehre': '{\\c{C}}a{\\u{g}}lar G{\\"u}l{\\c{c}}ehre', 'Oguzhan Celebi': 'O{\\u{g}}uzhan {\\c{C}}elebi',
            'Norman Schuerhoff': 'Norman Sch{\\"u}rhoff', 'Anders Reppen': 'A. Max Reppen', 'Max Reppen': 'A. Max Reppen',
            'Adrian E Raftery': 'Adrian E. Raftery', 'Turan Bali': 'Turan G. Bali', 'Yael Hochberg': 'Yael V. Hochberg',
            'David Bailey': 'David H. Bailey'}
JOURNAL_FIX = {'The Review of Financial Studies': 'Review of Financial Studies', 'The Journal of Finance': 'Journal of Finance',
               'The Journal of Financial Data Science': 'Journal of Financial Data Science',
               'The Annals of Statistics': 'Annals of Statistics', 'The Journal of Computational Finance': 'Journal of Computational Finance',
               'The Journal of Finance and Data Science': 'Journal of Finance and Data Science'}
TITLE_FIX = {'harvey2016cross': '\\ldots{} and the Cross-Section of Expected Returns'}
PAGE_FIX = {'hamilton1989new': '357--384'}

def protect(title):
    title = re.sub(r'<[^>]+>', '', title).replace('&amp;', '&').replace('&nbsp;', ' ').replace('&', '\\&')
    title = title.replace('’', "'").replace('‘', "'").replace('–', '--').replace('—', '---')
    title = title.replace('‐', '-').replace('‑', '-')
    title = re.sub(r'\s+', ' ', title).strip().rstrip('.')
    out = []
    for w in title.split(' '):
        core = re.sub(r'[^A-Za-z.\'\-]', '', w)
        parts = [re.sub(r'[^A-Za-z]', '', p) for p in core.split('-')]
        inner_caps = any(len(p) > 1 and any(c.isupper() for c in p[1:]) for p in parts)
        if core.lower().strip('.') in PROPER or inner_caps:
            m = re.match(r'^([^A-Za-z]*)(.*?)([:;,?!.]*)$', w)
            out.append(m.group(1) + '{' + m.group(2) + '}' + m.group(3))
        else:
            out.append(w)
    return ' '.join(out)

def fix_name(n):
    n = n.strip()
    if n.isupper() or (n.replace('.', '').replace(' ', '').isupper()):
        parts = []
        for p in n.split(' '):
            if len(p) <= 2 and p.endswith('.'):
                parts.append(p)
            else:
                parts.append('-'.join(s[:1] + s[1:].lower() for s in p.split('-')))
        n = ' '.join(parts)
    return n

def tex(s):
    rep = {'é': "{\\'e}", 'è': '{\\`e}', 'ö': '{\\"o}', 'ü': '{\\"u}', 'ä': '{\\"a}', 'ç': '{\\c{c}}', 'ğ': '{\\u{g}}',
           'Ç': '{\\c{C}}', 'Ö': '{\\"O}', 'á': "{\\'a}", 'í': "{\\'i}", 'ó': "{\\'o}", 'ú': "{\\'u}", 'ñ': '{\\~n}',
           'È': '{\\`E}', 'É': "{\\'E}", 'ø': '{\\o}', 'å': '{\\aa}', 'ß': '{\\ss}', 'à': '{\\`a}'}
    return ''.join(rep.get(c, c) for c in s)

def authors(v):
    names = v.get('author_names') or [a.strip() for a in (v.get('authors') or '').split(';') if a.strip()]
    return ' and '.join(NAME_FIX.get(fix_name(n), tex(fix_name(n))) for n in names)

def entry(key, doi, v):
    yr = YEAR_FIX.get(key) or v.get('issue_year') or v.get('year')
    t = TITLE_FIX.get(key) or protect(v.get('title') or '')
    a = authors(v)
    j = (v.get('journal') or '').replace('\u00ae', '').replace('&amp;', '\\&').strip()
    j = JOURNAL_FIX.get(j, j)
    if doi.startswith('10.2139/ssrn.'):
        num = doi.split('.')[-1]
        return (f"@misc{{{key},\n  author = {{{a}}},\n  title = {{{t}}},\n  year = {{{yr}}},\n"
                f"  howpublished = {{SSRN Working Paper No.~{num}}},\n  doi = {{{doi}}}\n}}")
    if doi.startswith('10.3386/w'):
        num = doi.split('/w')[-1]
        return (f"@techreport{{{key},\n  author = {{{a}}},\n  title = {{{t}}},\n  institution = {{National Bureau of Economic Research}},\n"
                f"  type = {{NBER Working Paper}},\n  number = {{{num}}},\n  year = {{{yr}}},\n  doi = {{{doi}}}\n}}")
    if key == 'hastie2009elements':
        return (f"@book{{{key},\n  author = {{{a}}},\n  title = {{The Elements of Statistical Learning: Data Mining, Inference, and Prediction}},\n"
                f"  edition = {{Second}},\n  publisher = {{Springer}},\n  address = {{New York}},\n  year = {{2009}},\n  doi = {{{doi}}}\n}}")
    if key in ('chen2016xgboost', 'akiba2019optuna', 'niculescu2005predicting', 'lin2017focal', 'cho2014learning'):
        book = {'chen2016xgboost': 'Proceedings of the 22nd {ACM} {SIGKDD} International Conference on Knowledge Discovery and Data Mining',
                'akiba2019optuna': 'Proceedings of the 25th {ACM} {SIGKDD} International Conference on Knowledge Discovery and Data Mining',
                'niculescu2005predicting': 'Proceedings of the 22nd International Conference on Machine Learning ({ICML})',
                'lin2017focal': 'Proceedings of the {IEEE} International Conference on Computer Vision ({ICCV})',
                'cho2014learning': 'Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing ({EMNLP})'}[key]
        tt = {'chen2016xgboost': '{XGBoost}: A Scalable Tree Boosting System',
              'akiba2019optuna': '{Optuna}: A Next-generation Hyperparameter Optimization Framework'}.get(key, t)
        pg = (v.get('page') or '').replace('-', '--')
        return (f"@inproceedings{{{key},\n  author = {{{a}}},\n  title = {{{tt}}},\n  booktitle = {{{book}}},\n"
                + (f"  pages = {{{pg}}},\n" if pg else '') + f"  year = {{{yr}}},\n  doi = {{{doi}}}\n}}")
    fields = [f"  author = {{{a}}}", f"  title = {{{t}}}", f"  journal = {{{j}}}"]
    if v.get('volume'): fields.append(f"  volume = {{{v['volume']}}}")
    if v.get('issue'): fields.append(f"  number = {{{v['issue']}}}")
    pg = PAGE_FIX.get(key) or (v.get('page') or '').replace('-', '--')
    if pg: fields.append(f"  pages = {{{pg}}}")
    fields += [f"  year = {{{yr}}}", f"  doi = {{{doi}}}"]
    return f"@article{{{key},\n" + ',\n'.join(fields) + "\n}"

MANUAL = r"""
% ---------- Entries without a Crossref DOI (checked against the publisher or arXiv record) ----------
@inproceedings{ke2017lightgbm,
  author = {Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and Chen, Wei and Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan},
  title = {{LightGBM}: A Highly Efficient Gradient Boosting Decision Tree},
  booktitle = {Advances in Neural Information Processing Systems 30},
  pages = {3146--3154},
  year = {2017}
}
@inproceedings{prokhorenkova2018catboost,
  author = {Prokhorenkova, Liudmila and Gusev, Gleb and Vorobev, Aleksandr and Dorogush, Anna Veronika and Gulin, Andrey},
  title = {{CatBoost}: Unbiased Boosting with Categorical Features},
  booktitle = {Advances in Neural Information Processing Systems 31},
  pages = {6638--6648},
  year = {2018},
  eprint = {1706.09516}, archivePrefix = {arXiv}
}
@inproceedings{grinsztajn2022tree,
  author = {Grinsztajn, L{\'e}o and Oyallon, Edouard and Varoquaux, Ga{\"e}l},
  title = {Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?},
  booktitle = {Advances in Neural Information Processing Systems 35, Datasets and Benchmarks Track},
  year = {2022},
  eprint = {2207.08815}, archivePrefix = {arXiv},
  doi = {10.48550/arXiv.2207.08815}
}
@inproceedings{bergstra2011algorithms,
  author = {Bergstra, James and Bardenet, R{\'e}mi and Bengio, Yoshua and K{\'e}gl, Bal{\'a}zs},
  title = {Algorithms for Hyper-Parameter Optimization},
  booktitle = {Advances in Neural Information Processing Systems 24},
  pages = {2546--2554},
  year = {2011}
}
@inproceedings{lundberg2017unified,
  author = {Lundberg, Scott M. and Lee, Su-In},
  title = {A Unified Approach to Interpreting Model Predictions},
  booktitle = {Advances in Neural Information Processing Systems 30},
  pages = {4765--4774},
  year = {2017},
  eprint = {1705.07874}, archivePrefix = {arXiv}
}
@article{probst2019tunability,
  author = {Probst, Philipp and Boulesteix, Anne-Laure and Bischl, Bernd},
  title = {Tunability: Importance of Hyperparameters of Machine Learning Algorithms},
  journal = {Journal of Machine Learning Research},
  volume = {20}, number = {53}, pages = {1--32},
  year = {2019},
  url = {https://www.jmlr.org/papers/v20/18-444.html}
}
@article{bergstra2012random,
  author = {Bergstra, James and Bengio, Yoshua},
  title = {Random Search for Hyper-Parameter Optimization},
  journal = {Journal of Machine Learning Research},
  volume = {13}, pages = {281--305},
  year = {2012},
  url = {https://www.jmlr.org/papers/v13/bergstra12a.html}
}
@article{cawley2010overfitting,
  author = {Cawley, Gavin C. and Talbot, Nicola L. C.},
  title = {On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation},
  journal = {Journal of Machine Learning Research},
  volume = {11}, pages = {2079--2107},
  year = {2010},
  url = {https://www.jmlr.org/papers/v11/cawley10a.html}
}
@article{fernandezdelgado2014hundreds,
  author = {Fern{\'a}ndez-Delgado, Manuel and Cernadas, Eva and Barro, Sen{\'e}n and Amorim, Dinani},
  title = {Do We Need Hundreds of Classifiers to Solve Real World Classification Problems?},
  journal = {Journal of Machine Learning Research},
  volume = {15}, pages = {3133--3181},
  year = {2014},
  url = {https://www.jmlr.org/papers/v15/delgado14a.html}
}
@incollection{platt1999probabilistic,
  author = {Platt, John C.},
  title = {Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods},
  booktitle = {Advances in Large Margin Classifiers},
  editor = {Smola, Alexander J. and Bartlett, Peter and Sch{\"o}lkopf, Bernhard and Schuurmans, Dale},
  publisher = {MIT Press},
  address = {Cambridge, MA},
  pages = {61--74},
  year = {1999}
}
@book{lopezdeprado2018advances,
  author = {L{\'o}pez de Prado, Marcos},
  title = {Advances in Financial Machine Learning},
  publisher = {Wiley},
  address = {Hoboken, NJ},
  year = {2018}
}
@techreport{kakhbod2025finfluencerscepr,
  author = {Kakhbod, Ali and Kazempour, Seyed Mohammad and Livdan, Dmitry and Sch{\"u}rhoff, Norman},
  title = {Finfluencers},
  institution = {Centre for Economic Policy Research},
  type = {CEPR Discussion Paper},
  number = {20204},
  year = {2025}
}
@techreport{kakhbod2024creative,
  author = {Kakhbod, Ali and Kogan, Leonid and Li, Peiyao and Papanikolaou, Dimitris},
  title = {Measuring Creative Destruction},
  institution = {MIT Sloan School of Management},
  type = {Research Paper},
  number = {7234-24},
  year = {2024}
}

% ---------- arXiv versions (records checked with the arXiv API; DOIs resolve at doi.org) ----------
@misc{kakhbod2025nolbert,
  author = {Kakhbod, Ali and Li, Peiyao},
  title = {{NoLBERT}: A No Lookahead(back) Foundational Language Model},
  year = {2025},
  howpublished = {arXiv preprint arXiv:2509.01110},
  eprint = {2509.01110}, archivePrefix = {arXiv},
  doi = {10.48550/arXiv.2509.01110}
}
@misc{foley2026wordcountscontexttopic,
  author = {Foley, Kevin and Hartadi, Jonathan and Prakash, Shivesh and Vatsal, Swapnil},
  title = {From Word Counts to Context: Topic Models for Asset Pricing},
  year = {2026},
  howpublished = {arXiv preprint arXiv:2609.34169},
  eprint = {2609.34169}, archivePrefix = {arXiv},
  doi = {10.48550/arXiv.2609.34169}
}
@misc{foley2026readingnewshindsightnolbert,
  author = {Foley, Kevin and Hartadi, Jonathan and Prakash, Shivesh and Takkallapalli, Charishma and Vatsal, Swapnil},
  title = {Reading the News Without Hindsight: {NoLBERT} Topics and the Cross-Section of Stock Returns},
  year = {2026},
  howpublished = {arXiv preprint arXiv:2610.22745},
  eprint = {2610.22745}, archivePrefix = {arXiv},
  doi = {10.48550/arXiv.2610.22745}
}
@misc{foley2026nolbertcallsreadingearningscalls,
  author = {Foley, Kevin and Hartadi, Jonathan and Prakash, Shivesh and Suwanphibun, Hino Wirachapong and Vatsal, Swapnil},
  title = {{NoLBERT-Calls}: Reading Earnings Calls Without Hindsight},
  year = {2026},
  howpublished = {arXiv preprint arXiv:2611.19849},
  eprint = {2611.19849}, archivePrefix = {arXiv},
  doi = {10.48550/arXiv.2611.19849}
}
@misc{foley2026nolbertcallsit,
  author = {Foley, Kevin and Hartadi, Jonathan and Prakash, Shivesh and Suwanphibun, Hino Wirachapong and Vatsal, Swapnil},
  title = {{NoLBERT} Calls It: What Managers Will Say, and When the Market Knows It},
  year = {2026},
  howpublished = {arXiv preprint arXiv:2611.41813},
  eprint = {2611.41813}, archivePrefix = {arXiv},
  doi = {10.48550/arXiv.2611.41813}
}
@misc{prakash2026nolbertcallsit,
  author = {Prakash, Shivesh and Foley, Kevin and Hartadi, Jonathan and Suwanphibun, Hino Wirachapong and Vatsal, Swapnil},
  title = {{NoLBERT} Calls It: What Managers Will Say, and When the Market Knows It},
  year = {2026},
  month = nov,
  howpublished = {SSRN Working Paper No.~7772063},
  doi = {10.2139/ssrn.7772063}
}
@misc{he2022perpetual,
  author = {He, Songrun and Manela, Asaf and Ross, Omri and von Wachter, Victor},
  title = {Fundamentals of Perpetual Futures},
  year = {2022},
  howpublished = {arXiv preprint arXiv:2212.06888},
  eprint = {2212.06888}, archivePrefix = {arXiv},
  doi = {10.48550/arXiv.2212.06888}
}
@misc{adams2007bayesian,
  author = {Adams, Ryan Prescott and MacKay, David J. C.},
  title = {{B}ayesian Online Changepoint Detection},
  year = {2007},
  howpublished = {arXiv preprint arXiv:0710.3742},
  eprint = {0710.3742}, archivePrefix = {arXiv},
  doi = {10.48550/arXiv.0710.3742}
}
@misc{glasserman2023lookahead,
  author = {Glasserman, Paul and Lin, Caden},
  title = {Assessing Look-Ahead Bias in Stock Return Predictions Generated by {GPT} Sentiment Analysis},
  year = {2023},
  howpublished = {arXiv preprint arXiv:2309.17322},
  eprint = {2309.17322}, archivePrefix = {arXiv},
  doi = {10.48550/arXiv.2309.17322}
}
@misc{lopezlira2025memorization,
  author = {Lopez-Lira, Alejandro and Tang, Yuehua and Zhu, Mingyin},
  title = {The Memorization Problem: Can We Trust {LLMs}' Economic Forecasts?},
  year = {2025},
  howpublished = {arXiv preprint arXiv:2504.14765},
  eprint = {2504.14765}, archivePrefix = {arXiv},
  doi = {10.48550/arXiv.2504.14765}
}
@misc{he2025chronologically,
  author = {He, Songrun and Lv, Linying and Manela, Asaf and Wu, Jimmy},
  title = {Chronologically Consistent Large Language Models},
  year = {2025},
  howpublished = {arXiv preprint arXiv:2502.21206},
  eprint = {2502.21206}, archivePrefix = {arXiv},
  doi = {10.48550/arXiv.2502.21206}
}
@misc{yan2026datedgpt,
  author = {Yan, Yutong and Tang, Raphael and Gao, Zhenyu and Jiang, Wenxi and Lu, Yao},
  title = {{DatedGPT}: Preventing Lookahead Bias in Large Language Models with Time-Aware Pretraining},
  year = {2026},
  howpublished = {arXiv preprint arXiv:2603.11838},
  eprint = {2603.11838}, archivePrefix = {arXiv},
  doi = {10.48550/arXiv.2603.11838}
}
"""

with open(OUT, 'w') as f:
    f.write('% references.bib for "What Can Machine Learning Learn About Bitcoin\'s Next-Day Direction?"\n')
    f.write('% Generated by tools/make_bib.py from verified Crossref records, plus hand-written entries.\n\n')
    for key, doi in dois.items():
        if key in SKIP: continue
        f.write(entry(key, doi, meta[key]) + '\n\n')
    f.write(MANUAL)
print('wrote', OUT)
