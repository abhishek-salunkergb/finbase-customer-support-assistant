import { useEffect, useRef, useState } from "react";
import { checkBackendHealth, streamChatQuestion } from "./api/chatApi";
import ChatInput from "./components/ChatInput";
import ChatMessage from "./components/ChatMessage";
import Header from "./components/Header";
import WelcomeScreen from "./components/WelcomeScreen";

function createId(prefix) {
  if (typeof crypto !== "undefined" && crypto.randomUUID) {
    return `${prefix}-${crypto.randomUUID()}`;
  }
  return `${prefix}-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [backendStatus, setBackendStatus] = useState({
    checking: true,
    online: false,
    openaiStatus: "checking",
  });

  const chatScrollRef = useRef(null);
  const endOfChatRef = useRef(null);
  const isNearBottomRef = useRef(true);
  const abortControllerRef = useRef(null);
  const prevMessageCountRef = useRef(0);

  useEffect(() => {
    let active = true;
    checkBackendHealth().then((health) => {
      if (active) {
        setBackendStatus({
          checking: false,
          online: health.online,
          openaiStatus: health.openaiStatus,
        });
      }
    });
    return () => {
      active = false;
      abortControllerRef.current?.abort();
    };
  }, []);

  function handleScroll() {
    const el = chatScrollRef.current;
    if (!el) {
      return;
    }
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    isNearBottomRef.current = distanceFromBottom < 140;
  }

  useEffect(() => {
    if (messages.length === 0) {
      if (chatScrollRef.current) {
        chatScrollRef.current.scrollTop = 0;
      }
      isNearBottomRef.current = true;
      prevMessageCountRef.current = 0;
      return;
    }

    const isStreamingActive = messages.some((msg) => msg.streaming);
    const countChanged = messages.length !== prevMessageCountRef.current;
    prevMessageCountRef.current = messages.length;

    if (!isNearBottomRef.current) {
      return;
    }

    if (isStreamingActive) {
      endOfChatRef.current?.scrollIntoView({ behavior: "auto", block: "end" });
    } else if (countChanged || isLoading) {
      endOfChatRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [messages, isLoading]);

  async function handleSendQuestion(question) {
    const trimmed = question.trim();
    if (!trimmed || isLoading) {
      return;
    }

    const conversationContext = messages
      .filter((msg) => msg.role === "user")
      .slice(-5)
      .map((msg) => msg.text);

    const userMsg = {
      id: createId("user"),
      role: "user",
      text: trimmed,
      createdAt: new Date().toISOString(),
    };
    const streamMsgId = createId("assistant");

    const controller = new AbortController();
    abortControllerRef.current = controller;
    isNearBottomRef.current = true;

    setMessages((prev) => [...prev, userMsg]);
    setIsLoading(true);

    try {
      await streamChatQuestion(trimmed, {
        topK: 5,
        conversationContext,
        signal: controller.signal,
        onToken: (delta) => {
          setMessages((prev) => {
            const exists = prev.some((msg) => msg.id === streamMsgId);
            if (!exists) {
              return [
                ...prev,
                {
                  id: streamMsgId,
                  role: "assistant",
                  streaming: true,
                  answer: delta,
                  createdAt: new Date().toISOString(),
                },
              ];
            }
            return prev.map((msg) =>
              msg.id === streamMsgId
                ? { ...msg, answer: `${msg.answer}${delta}` }
                : msg
            );
          });
        },
        onDone: (payload) => {
          setMessages((prev) => {
            const finalized = {
              id: streamMsgId,
              role: "assistant",
              streaming: false,
              payload,
              createdAt: new Date().toISOString(),
            };
            const exists = prev.some((msg) => msg.id === streamMsgId);
            return exists
              ? prev.map((msg) => (msg.id === streamMsgId ? finalized : msg))
              : [...prev, finalized];
          });
          setBackendStatus((prev) => ({ ...prev, checking: false, online: true }));
        },
      });
    } catch (err) {
      if (err?.name === "AbortError") {
        return;
      }
      setMessages((prev) => {
        const cleaned = prev.filter((msg) => msg.id !== streamMsgId);
        return [
          ...cleaned,
          {
            id: createId("error"),
            role: "assistant",
            question: trimmed,
            error: err?.message || "Something went wrong while contacting the FinBase assistant.",
            errorCode: err?.errorCode || "REQUEST_FAILED",
            createdAt: new Date().toISOString(),
          },
        ];
      });
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      setIsLoading(false);
    }
  }

  function handleResetChat() {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setIsLoading(false);
    setMessages([]);
  }

  const waitingForFirstToken =
    isLoading && !messages.some((msg) => msg.streaming);

  return (
    <div className="app-shell">
      <Header
        backendStatus={backendStatus}
        hasMessages={messages.length > 0}
        onResetChat={handleResetChat}
      />

      <main className="workspace">
        <div ref={chatScrollRef} className="chat-scroll" onScroll={handleScroll}>
          <div className={`chat-column ${messages.length === 0 ? "chat-column--welcome" : ""}`}>
            {messages.length === 0 ? (
              <WelcomeScreen onSelectQuestion={handleSendQuestion} disabled={isLoading} />
            ) : (
              <div className="message-list" aria-live="polite">
                {messages.map((msg) => (
                  <ChatMessage
                    key={msg.id}
                    message={msg}
                    onRetry={handleSendQuestion}
                    onSelectSuggestion={handleSendQuestion}
                    isLoading={isLoading}
                  />
                ))}

                {waitingForFirstToken && (
                  <div className="message-row message-row--assistant">
                    <div className="message-loading" role="status">
                      <div className="typing-dots" aria-hidden="true">
                        <span />
                        <span />
                        <span />
                      </div>
                      <span>Searching FinBase policy documents...</span>
                    </div>
                  </div>
                )}

                <div ref={endOfChatRef} className="scroll-anchor" />
              </div>
            )}
          </div>
        </div>

        <div className="composer-region">
          <div className="composer-region__inner">
            <ChatInput onSubmit={handleSendQuestion} isLoading={isLoading} />
          </div>
        </div>
      </main>
    </div>
  );
}
