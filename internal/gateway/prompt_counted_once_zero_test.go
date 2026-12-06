package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/yetone/magpie/internal/provider"
)

// The last prompt count may leave no uncached input: the whole prompt was
// read from the cache. That zero is a complete snapshot, not a missing
// count, and must replace the whole Input held from an earlier chunk on
// every client protocol.
func TestPromptCountedOnceWhenWholePromptCached(t *testing.T) {
	for _, tc := range []struct {
		name  string
		path  string
		body  string
		check func(*testing.T, string)
	}{
		{"responses stream", "/v1/responses", `{"model":"fake/m1","input":"hi","stream":true}`, checkResponsesPromptUsage},
		{"responses whole", "/v1/responses", `{"model":"fake/m1","input":"hi","stream":false}`, checkResponsesPromptUsage},
		{"messages stream", "/v1/messages", `{"model":"fake/m1","max_tokens":100,"stream":true,"messages":[{"role":"user","content":"hi"}]}`, checkMessagesPromptUsage},
		{"messages whole", "/v1/messages", `{"model":"fake/m1","max_tokens":100,"stream":false,"messages":[{"role":"user","content":"hi"}]}`, checkMessagesPromptUsage},
		{"chat stream", "/v1/chat/completions", `{"model":"fake/m1","stream":true,"messages":[{"role":"user","content":"hi"}]}`, checkChatPromptUsage},
		{"chat whole", "/v1/chat/completions", `{"model":"fake/m1","stream":false,"messages":[{"role":"user","content":"hi"}]}`, checkChatPromptUsage},
		{"gemini stream", "/v1beta/models/fake/m1:streamGenerateContent?alt=sse", `{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`, checkGeminiPromptUsage},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fresh(t)
			up := chatStreamer(t, []string{
				`{"id":"c1","object":"chat.completion.chunk","model":"m1","choices":[{"index":0,"delta":{"role":"assistant","content":""}}],"usage":{"prompt_tokens":2006,"completion_tokens":0,"total_tokens":2006,"prompt_tokens_details":{"cached_tokens":0}}}`,
				`{"id":"c1","object":"chat.completion.chunk","model":"m1","choices":[{"index":0,"delta":{"content":"ok"}}],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0,"prompt_tokens_details":{"cached_tokens":0}}}`,
				`{"id":"c1","object":"chat.completion.chunk","model":"m1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":2006,"completion_tokens":300,"total_tokens":2306,"prompt_tokens_details":{"cached_tokens":0}}}`,
				`{"id":"c1","object":"chat.completion.chunk","model":"m1","choices":[],"usage":{"prompt_tokens":2006,"completion_tokens":300,"total_tokens":2306,"prompt_tokens_details":{"cached_tokens":2006}}}`,
			})
			if err := provider.Save(provider.Provider{ID: "fake", Name: "Fake", Key: "k", Models: []string{"m1"}, Chat: up.URL + "/v1"}); err != nil {
				t.Fatal(err)
			}
			code, reply := post(t, tc.path, tc.body)
			if code != 200 {
				t.Fatalf("%d %s", code, reply)
			}
			tc.check(t, reply)
			if r := lastUsage(t); r.Input != 0 || r.CacheRead != 2006 || r.Output != 300 {
				t.Errorf("ledger = %+v; want in=0 cache_read=2006 out=300", r)
			}
		})
	}
}

// Gemini's decoder feeds the same promptCount.fit path. Its final usage
// arrives with the STOP chunk, after KStart has already told the whole
// prompt, so an all-cache-hit zero must replace that earlier Input too.
func TestPromptCountedOnceWhenWholePromptCachedGeminiUpstream(t *testing.T) {
	for _, tc := range []struct {
		name  string
		path  string
		body  string
		check func(*testing.T, string)
	}{
		{"responses", "/v1/responses", `{"model":"fake/m1","input":"hi","stream":true}`, checkResponsesPromptUsage},
		{"messages", "/v1/messages", `{"model":"fake/m1","max_tokens":100,"stream":true,"messages":[{"role":"user","content":"hi"}]}`, checkMessagesPromptUsage},
		{"chat", "/v1/chat/completions", `{"model":"fake/m1","stream":true,"messages":[{"role":"user","content":"hi"}]}`, checkChatPromptUsage},
		{"gemini", "/v1beta/models/fake/m1:streamGenerateContent?alt=sse", `{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`, checkGeminiPromptUsage},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fresh(t)
			up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				io.Copy(io.Discard, r.Body)
				w.Header().Set("Content-Type", "text/event-stream")
				io.WriteString(w, vertexSSE(
					`{"candidates":[{"content":{"role":"model","parts":[{"text":""}]}}],"usageMetadata":{"promptTokenCount":2006,"candidatesTokenCount":0,"totalTokenCount":2006,"cachedContentTokenCount":0}}`,
					`{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]}}]}`,
					`{"candidates":[{"content":{"role":"model","parts":[]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":2006,"candidatesTokenCount":300,"totalTokenCount":2306,"cachedContentTokenCount":2006}}`,
				))
			}))
			t.Cleanup(up.Close)
			if err := provider.Save(provider.Provider{ID: "fake", Name: "Fake", Key: "k", Models: []string{"m1"}, Gemini: up.URL + "/v1beta"}); err != nil {
				t.Fatal(err)
			}
			code, reply := post(t, tc.path, tc.body)
			if code != 200 {
				t.Fatalf("%d %s", code, reply)
			}
			tc.check(t, reply)
			if r := lastUsage(t); r.Input != 0 || r.CacheRead != 2006 || r.Output != 300 {
				t.Errorf("ledger = %+v; want in=0 cache_read=2006 out=300", r)
			}
		})
	}
}

func TestPromptInputSnapshotRequiresWholePrompt(t *testing.T) {
	var p promptCount
	u := p.fit(Usage{Input: 9}, 0)
	if u.promptInputSnapshot {
		t.Fatal("a cache-only update is not a whole-prompt snapshot")
	}
	u = p.fit(Usage{Input: 9}, 2006)
	if !u.promptInputSnapshot || u.Input != 2006 {
		t.Fatalf("whole-prompt snapshot = %+v; want marked with input 2006", u)
	}
}

func checkResponsesPromptUsage(t *testing.T, reply string) {
	t.Helper()
	var told struct {
		Input   int `json:"input_tokens"`
		Total   int `json:"total_tokens"`
		Details struct {
			Cached int `json:"cached_tokens"`
		} `json:"input_tokens_details"`
	}
	var raw []byte
	for _, ev := range events(reply) {
		if ev["type"] == "response.completed" {
			raw, _ = json.Marshal(ev["response"].(map[string]any)["usage"])
		}
	}
	if len(raw) == 0 {
		var whole struct {
			Usage json.RawMessage `json:"usage"`
		}
		if err := json.Unmarshal([]byte(reply), &whole); err != nil {
			t.Fatal(err)
		}
		raw = whole.Usage
	}
	if err := json.Unmarshal(raw, &told); err != nil {
		t.Fatal(err)
	}
	if told.Input != 2006 || told.Details.Cached != 2006 || told.Total != 2306 {
		t.Errorf("responses usage = %+v; want input=2006 cached=2006 total=2306", told)
	}
}

func checkMessagesPromptUsage(t *testing.T, reply string) {
	t.Helper()
	u := messagesUsage(t, reply)
	if u["input_tokens"] != 0 || u["cache_read_input_tokens"] != 2006 || u["output_tokens"] != 300 {
		t.Errorf("messages usage %v; want input=0 cache_read=2006 output=300", u)
	}
}

func checkChatPromptUsage(t *testing.T, reply string) {
	t.Helper()
	var told struct {
		Input   int `json:"prompt_tokens"`
		Total   int `json:"total_tokens"`
		Details struct {
			Cached int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	}
	var raw []byte
	for _, ev := range events(reply) {
		if usage, ok := ev["usage"]; ok {
			raw, _ = json.Marshal(usage)
		}
	}
	if len(raw) == 0 {
		var whole struct {
			Usage json.RawMessage `json:"usage"`
		}
		if err := json.Unmarshal([]byte(reply), &whole); err != nil {
			t.Fatal(err)
		}
		raw = whole.Usage
	}
	if err := json.Unmarshal(raw, &told); err != nil {
		t.Fatal(err)
	}
	if told.Input != 2006 || told.Details.Cached != 2006 || told.Total != 2306 {
		t.Errorf("chat usage = %+v; want prompt=2006 cached=2006 total=2306", told)
	}
}

func checkGeminiPromptUsage(t *testing.T, reply string) {
	t.Helper()
	var told struct {
		Prompt int `json:"promptTokenCount"`
		Cached int `json:"cachedContentTokenCount"`
		Output int `json:"candidatesTokenCount"`
		Total  int `json:"totalTokenCount"`
	}
	for _, ev := range events(reply) {
		if usage, ok := ev["usageMetadata"]; ok {
			b, _ := json.Marshal(usage)
			if err := json.Unmarshal(b, &told); err != nil {
				t.Fatal(err)
			}
		}
	}
	if told.Prompt != 2006 || told.Cached != 2006 || told.Output != 300 || told.Total != 2306 {
		t.Errorf("gemini usage = %+v; want prompt=2006 cached=2006 output=300 total=2306", told)
	}
}
