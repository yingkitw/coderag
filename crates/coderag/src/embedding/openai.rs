//! OpenAI-compatible embeddings API client.
//!
//! Talks to any endpoint implementing `POST {base_url}/embeddings`
//! (`OpenAI`, Azure AI gateways, Ollama, vLLM, LM Studio, ...). Requests are
//! batched, retried with exponential backoff on 429/5xx/network errors, and
//! responses are re-ordered by the API's own `index` field before validation.

use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::time::sleep;

use crate::error::{Error, Result};

use super::EmbeddingProvider;

/// Hard cap matching the OpenAI batch limit; smaller configured batch sizes
/// win.
const API_MAX_BATCH: usize = 2048;
const MAX_ATTEMPTS: u32 = 5;

/// Client for an OpenAI-compatible embeddings endpoint.
#[derive(Debug, Clone)]
pub struct OpenAiEmbeddings {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
    dimensions: Option<usize>,
    batch_size: usize,
}

impl OpenAiEmbeddings {
    /// Creates a client. `dimensions` is forwarded as the API's Matryoshka
    /// truncation parameter when set.
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
        dimensions: Option<usize>,
    ) -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(90))
                .build()
                .expect("reqwest client"),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            model: model.into(),
            dimensions,
            batch_size: API_MAX_BATCH,
        }
    }

    /// Overrides the batch size (≤ 2048).
    pub fn with_batch_size(mut self, size: usize) -> Self {
        self.batch_size = size.clamp(1, API_MAX_BATCH);
        self
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        #[derive(Serialize)]
        struct Request<'a> {
            model: &'a str,
            input: &'a [String],
            #[serde(skip_serializing_if = "Option::is_none")]
            dimensions: Option<usize>,
        }
        #[derive(Deserialize)]
        struct Response {
            data: Vec<Datum>,
        }
        #[derive(Deserialize)]
        struct Datum {
            index: usize,
            embedding: Vec<f32>,
        }

        let body = Request {
            model: &self.model,
            input: texts,
            dimensions: self.dimensions,
        };
        let url = format!("{}/embeddings", self.base_url);

        let mut attempt = 0u32;
        loop {
            attempt += 1;
            let result = self
                .client
                .post(&url)
                .bearer_auth(&self.api_key)
                .json(&body)
                .send()
                .await;

            match result {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        let parsed: Response = resp.json().await.map_err(Error::Http)?;
                        let mut data = parsed.data;
                        data.sort_by_key(|d| d.index);
                        let vectors: Vec<Vec<f32>> =
                            data.into_iter().map(|d| d.embedding).collect();
                        if vectors.len() != texts.len() {
                            return Err(Error::Embed(format!(
                                "provider returned {} vectors for {} inputs",
                                vectors.len(),
                                texts.len()
                            )));
                        }
                        if let Some(dim) = self.dimensions {
                            if vectors.iter().any(|v| v.len() != dim) {
                                return Err(Error::Embed(format!(
                                    "provider returned vectors of unexpected dimensionality (expected {dim})"
                                )));
                            }
                        }
                        return Ok(vectors);
                    }
                    let detail = resp.text().await.unwrap_or_default();
                    let retryable = status.as_u16() == 429 || status.is_server_error();
                    if !retryable || attempt >= MAX_ATTEMPTS {
                        return Err(Error::Embed(format!(
                            "embeddings API returned {status}: {detail}"
                        )));
                    }
                    tracing::warn!(
                        attempt,
                        status = %status,
                        "embeddings API error, retrying with backoff"
                    );
                }
                Err(err) => {
                    if attempt >= MAX_ATTEMPTS {
                        return Err(Error::Embed(format!(
                            "embeddings API unreachable after {MAX_ATTEMPTS} attempts: {err}"
                        )));
                    }
                    tracing::warn!(attempt, error = %err, "embeddings request failed, retrying");
                }
            }
            let backoff = Duration::from_millis(500u64.saturating_mul(1 << (attempt - 1)));
            sleep(backoff.min(Duration::from_secs(10_000))).await;
        }
    }
}

#[async_trait]
impl EmbeddingProvider for OpenAiEmbeddings {
    fn id(&self) -> &'static str {
        "openai"
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn dimensions(&self) -> usize {
        self.dimensions.unwrap_or(1536)
    }

    async fn embed(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(self.batch_size.max(1)) {
            out.extend(self.embed_batch(chunk).await?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    fn spawn_mock(handler: impl Fn(&str, &str) -> (u16, String) + Send + Sync + 'static) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handler = Arc::new(handler);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else {
                    continue;
                };
                let handler = Arc::clone(&handler);
                thread::spawn(move || {
                    let (head, body) = read_request(&mut stream);
                    let (status, response) = handler(&head, &body);
                    let reason = match status {
                        200 => "OK",
                        400 => "Bad Request",
                        429 => "Too Many Requests",
                        500 => "Internal Server Error",
                        _ => "Status",
                    };
                    write!(
                        stream,
                        "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{response}",
                        response.len()
                    )
                    .unwrap();
                });
            }
        });
        format!("http://{addr}")
    }

    fn read_request(stream: &mut std::net::TcpStream) -> (String, String) {
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            stream.read_exact(&mut byte).unwrap();
            head.push(byte[0]);
        }
        let head_text = String::from_utf8_lossy(&head).to_lowercase();
        let content_length = head_text
            .lines()
            .find_map(|line| line.strip_prefix("content-length:"))
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let mut body = vec![0u8; content_length];
        stream.read_exact(&mut body).unwrap();
        (head_text, String::from_utf8(body).unwrap())
    }

    fn embedding_response(count: usize) -> String {
        let data: Vec<_> = (0..count)
            .rev()
            .map(|index| json!({"index": index, "embedding": [index as f32, 0.0]}))
            .collect();
        json!({"data": data}).to_string()
    }

    #[tokio::test]
    async fn batches_reorders_and_sends_request_shape() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&calls);
        let url = spawn_mock(move |head, body| {
            seen.lock()
                .unwrap()
                .push((head.to_string(), body.to_string()));
            let value: Value = serde_json::from_str(body).unwrap();
            let input = value["input"].as_array().unwrap();
            let data: Vec<_> = input
                .iter()
                .enumerate()
                .rev()
                .map(|(index, text)| {
                    let number = match text.as_str().unwrap() {
                        "zero" => 0.0,
                        "one" => 1.0,
                        "two" => 2.0,
                        _ => 99.0,
                    };
                    json!({"index": index, "embedding": [number, 0.0]})
                })
                .collect();
            (200, json!({"data": data}).to_string())
        });
        let provider = OpenAiEmbeddings::new(format!("{url}/"), "secret", "test-model", Some(2))
            .with_batch_size(2);

        let vectors = provider
            .embed(vec!["zero".into(), "one".into(), "two".into()])
            .await
            .unwrap();

        assert_eq!(
            vectors,
            vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![2.0, 0.0]]
        );
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert!(calls[0].0.starts_with("post /embeddings"));
        assert!(calls[0].0.contains("authorization: bearer secret"));
        let first: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(first["model"], "test-model");
        assert_eq!(first["dimensions"], 2);
        assert_eq!(first["input"], json!(["zero", "one"]));
        let second: Value = serde_json::from_str(&calls[1].1).unwrap();
        assert_eq!(second["input"], json!(["two"]));
    }

    #[tokio::test]
    async fn retryable_status_is_retried() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&attempts);
        let url = spawn_mock(move |_, _| {
            if seen.fetch_add(1, Ordering::SeqCst) == 0 {
                (500, json!({"error": "try again"}).to_string())
            } else {
                (200, embedding_response(1))
            }
        });
        let provider = OpenAiEmbeddings::new(url, "secret", "test-model", Some(2));

        let vectors = provider.embed(vec!["text".into()]).await.unwrap();

        assert_eq!(vectors, vec![vec![0.0, 0.0]]);
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn hard_status_is_not_retried() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&attempts);
        let url = spawn_mock(move |_, _| {
            seen.fetch_add(1, Ordering::SeqCst);
            (400, json!({"error": "bad request"}).to_string())
        });
        let provider = OpenAiEmbeddings::new(url, "secret", "test-model", Some(2));

        let err = provider.embed(vec!["text".into()]).await.unwrap_err();

        assert!(err.to_string().contains("400"), "{err}");
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn wrong_result_count_is_rejected() {
        let url = spawn_mock(|_, _| (200, json!({"data": []}).to_string()));
        let provider = OpenAiEmbeddings::new(url, "secret", "test-model", Some(2));

        let err = provider.embed(vec!["text".into()]).await.unwrap_err();

        assert!(err.to_string().contains("0 vectors for 1 inputs"), "{err}");
    }

    #[tokio::test]
    async fn wrong_dimensionality_is_rejected() {
        let url = spawn_mock(|_, _| {
            (
                200,
                json!({"data": [{"index": 0, "embedding": [1.0, 2.0, 3.0]}]}).to_string(),
            )
        });
        let provider = OpenAiEmbeddings::new(url, "secret", "test-model", Some(2));

        let err = provider.embed(vec!["text".into()]).await.unwrap_err();

        assert!(
            err.to_string().contains("unexpected dimensionality"),
            "{err}"
        );
    }

    #[test]
    fn provider_metadata_and_batch_clamping() {
        let provider =
            OpenAiEmbeddings::new("http://localhost/", "key", "model", None).with_batch_size(0);
        assert_eq!(provider.id(), "openai");
        assert_eq!(provider.model(), "model");
        assert_eq!(provider.dimensions(), 1536);
        assert_eq!(provider.base_url, "http://localhost");
        assert_eq!(provider.batch_size, 1);
    }
}
