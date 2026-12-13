# Privacy Policy Analyzer

[Read the 46 cases / 中文条款解读](nlp_outputs_final/research/cases.csv) · [Company CSV](nlp_outputs_final/company_aggregated.csv) · [Clause evidence](nlp_outputs_final/research/evidence.csv) · [Recipient review](nlp_outputs_final/research/recipient_check.csv) · [Methods](research/README.md)

This project compares what privacy notices say about data use, retention and user choices. Start with a question, check the quoted language and inspect the document scope before comparing companies. Each observation refers to a saved snapshot. A policy cannot establish what a service actually does.

The included corpus contains **33 documents collected on May 16, 2026 UTC**. Collection recorded 26 primary requests, five fallbacks and two archive results. Some captures are tables, regional notices or single sections. The collection date may differ from the effective date and the archive date.

## 从问题读到原文

在 [cases.csv](nlp_outputs_final/research/cases.csv) 按 `case_id` 查找。每行附中文解读、适用范围、原文和字符位置。解读由 AI 对快照逐段整理，未经独立人工审定。自动规则的结果另存在 [evidence.csv](nlp_outputs_final/research/evidence.csv)。

| 具体问题 | 可以从快照确认的边界 | 案例 |
| --- | --- | --- |
| 退出训练后哪些内容仍可能用于模型改进？ | Anthropic 区分被标记作安全审查和用户主动报告的内容。Mistral 客户附录另列点赞或点踩时的关联输入、输出，未说明选择冲突时的优先级。 | `anthropic-01`、`mistral-02` |
| 清除 Cookie 是否影响退出选择？ | Cohere 的广告退出需要逐个浏览器设置，清除 Cookie 后要重新操作。Perplexity 归档条款另写明网站手动广告选择优先于 GPC。 | `cohere-03`、`perplexity-01` |
| 保存 18 个月后是否删除？ | The Trade Desk 写的是假名化数据最多 18 个月，后续去标识化或聚合后可再存最多 3 年，且客户和合作伙伴数据另计。 | `the_trade_desk-01` |
| 广告伙伴一定是接收方吗？ | TikTok 的一段条款描述相反方向，合作伙伴向平台提供站外行为及标识符。 | `tiktok-02` |

## Run offline

From a checkout with Python 3.10 or later, run the following command. The research pass uses the standard library, reads local JSON files and makes no requests.

```bash
python -m privacy_analyzer.research --out nlp_outputs/research
```

The result includes 949 rule matches over 25 topics, 142 control contexts, 24 time expressions and 231 previously extracted recipient rows. The 46 annotated cases are a separate reading of the included documents. The matching engine does not invent new interpretations for a replacement document.

To rebuild the wide CSV with the archived chunk metrics, install pandas and use the cache. The pipeline verifies the current chunk texts, company names, categories and IDs first.

```bash
python -m pip install '.[aggregate]'
python nlp_pipeline_final.py --reuse-chunks nlp_outputs_final/chunks_analyzed.csv --output-dir nlp_outputs
```

For other snapshots, pass a directory containing one JSON file per organization. Each needs `analysis.full_text`. The fields `company`, `category`, `source_url`, `retrieval_url`, `data_source`, `scraped_at`, `analysis.sections` and `analysis.semantic_supply_chain` add context. A missing company defaults to the filename stem. Keep collection logs in `collection_log.json`.

```bash
python -m privacy_analyzer.research --reports current --previous earlier --out comparison
```

This also writes `changes.csv` for added and removed matching clauses. Compare the same organizations. Changes in source coverage, punctuation and page layout can produce differences. Review the text before claiming a policy change.

## Interpreting the old scores

* **Intent coverage was 0/311.** All archived chunk labels were skipped. The five percentage columns now stay blank until valid classifications exist. For partial runs they use only classified chunks, with coverage reported separately.
* **The old extractor used a wide definition of buyer.** Among 78 rows tagged buyer, eight contain a literal recipient name and sale-related wording in the same segment of at most 800 characters. Even that co-occurrence needs review. The 78 labels measure model output, not sales. The updated optional extractor requires a verbatim excerpt and explicit sale wording in its instructions. The archived labels have been retained for auditing.
* **Cross-border transfer is unknown for 216 of 231 recipient rows.** Five true and ten false flags give only 15 known model values. The percentage now uses known values. The opacity proxy is blank with no recipients. A syntax score or a phrase count cannot establish deceptive design or a consent default.
* **Scope varies.** Amazon's fallback covers AWS, Mistral's is a customer addendum and LiveRamp's page points to other notices. LinkedIn is in Chinese. English readability and syntax scores are suppressed for that report. The original charts, chunk files, collection summary and [collection log notes](refine.md) are historical artifacts and retain the original limitations.

## Optional collection and NLP

```bash
python -m pip install '.[collect]'
python -m playwright install chromium
python main.py https://example.org/privacy --json report.json
python batch_collect.py --no-llm
python -m privacy_analyzer.research --reports prepared_reports --out new-research
```

Collection contacts the listed sites and may use archive services. Check retrieval scope and permissions before collecting. For remote entity extraction install `.[collect,extract]`, set `NVIDIA_API_KEY` and omit `--no-llm`. This sends policy passages to NVIDIA. A fresh collection may take considerable time. Failed chunks are recorded and incomplete checkpoints are retried. Existing legacy extractions are reused unless you pass `--fresh`.

To run the optional syntax and figure pipeline, install `.[nlp]`, then run `python -m spacy download en_core_web_sm` and `python nlp_pipeline_final.py --reports-dir prepared_reports --skip-intent`. Set `HF_TOKEN` and omit `--skip-intent` to send the first 1,500 characters of each eligible chunk to Hugging Face. Figure export may require Chrome. These remote and optional stages are independent of offline evidence retrieval.

## Checks

```bash
python -m pip install '.[aggregate]' 'pydantic>=2,<3'
python -m unittest discover -s tests -v
```

Tests replay the included corpus, check original text offsets and exports, exercise scope and negation cases, and simulate partial model failures. These are regression checks. No population-level accuracy estimate has been established.

## License

[MIT](LICENSE) for the software. Quoted policies and saved source materials remain attributable to their respective publishers.
