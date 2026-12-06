# 0097. ローカル LLM 翻訳のバックエンドは汎用にせず、PLaMo 3 Translate の契約に専用化する

- Status: Proposed
- Date: 2026-12-06
- 効力: 既定
- Related: [spec](../superpowers/specs/2026-12-06-translation-plamo-local-llm-design.md), [0096](0096-local-llm-translation-via-external-server.md)

## Context

[0096](0096-local-llm-translation-via-external-server.md) で、翻訳は外部の `llama-server` に Chat Completions API で依頼すると決めた。その API は OpenAI 互換なので、「任意のチャットモデルにプロンプトで翻訳させる汎用バックエンド」として作ることもできる。

一方 PLaMo 3 Translate は指示チューニングされたチャットモデルではない。翻訳の指定は自然文のプロンプトではなく、GGUF に埋め込まれたチャットテンプレートへの引数 (`chat_template_kwargs` の `target_lang` / `source_lang` / `form`) で渡し、生成の打ち切りは専用の制御トークン (`<|plamo:tag|>` / `<|plamo:bos|>`) を stop に指定する。温度は 0 が指定されている。これらはモデルカードが定める契約で、2026-12-06 に実機 (llama.cpp b13024、2B / 8B の Q4_K_M) で応答を確認した。

## Decision

バックエンドは PLaMo 3 Translate 専用とし、`worker_type` の値も設定セクションもモデル名 (`PLAMO` / `[plamo]`) で呼ぶ。

- 翻訳先・翻訳元・文体は `chat_template_kwargs` で渡す。経路の言語コードは変換せずそのまま渡す。
- stop トークンと温度 0 はコードの定数とし、設定に出さない。
- 設定に出すのは、接続先・モデル名 (サーバーの alias)・文体・タイムアウト・再試行・生成上限だけにする。

## Alternatives rejected

- **汎用の「OpenAI 互換 LLM 翻訳」バックエンド (プロンプト雛形を設定で持つ)** — 汎用チャットモデルは訳文の前後に説明や引用符を付けるため、出力の後処理とプロンプト調整が利用者の仕事になり、字幕に余計な文字が出る失敗が設定次第で起きる。PLaMo はその問題を契約で解いている。汎用化はその利点を捨てて設定面を広げるだけで、いま使いたいモデルは 1 つしかない。
- **`system` メッセージの `[plamo-translate]` 記法で指定する** — モデルカード上、`chat_template_kwargs` を渡せないクライアント (LM Studio / Ollama) 向けの代替経路である。接続先は [0096](0096-local-llm-translation-via-external-server.md) で `llama-server` と決めており、正規の経路を使えるのに文字列の組み立てと解釈を挟む理由が無い。
- **PFML3 プロンプトを自前で組み立てて Completions API に投げる** — テンプレートの内容をこのリポジトリに複製することになり、モデル側のテンプレート更新 (実際 2026-11-08 に既定の挙動が変わっている) に追随できなくなる。
- **言語コードの対応表を持つ** — 現在使っている `en` / `ru` / `ja` は Google と PLaMo で同じコードである。違うのは中国語などで、使っていない言語のための表を保守する理由が無い。

## Consequences

- 訳文に余計な前置きや制御トークンが混ざる経路が、設定の誤りでは開かない。
- Ollama / LM Studio 経由では `chat_template_kwargs` が届かないため、このバックエンドは使えない (`llama-server` 前提)。
- 別のモデルに替えたくなったら、`[plamo]` の設定変更では済まず、新しい `worker_type` を足すことになる。PLaMo 3 Translate のサイズ違い (0.8B〜31B) は同じ契約なので、モデル名の変更だけで替えられる。
- モデルカードの契約 (引数名・stop トークン) が将来の版で変わると、コードの定数を直す必要がある。
- Google で通っていた言語コードが PLaMo では通らないことがある (例: 中国語)。経路の `t=` をバックエンドに合わせて書くのは利用者の責務になる。
