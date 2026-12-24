import { useRef, useState } from "react";

const EXAMPLES = [
  "What are the symptoms of a blood clot in the leg?",
  "How is rabies prevented after an animal bite?",
  "What are the side effects of Ozempic?",
  "What is the maximum daily dose of ibuprofen?",
];

async function askApi(question) {
  const response = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
  if (response.status === 422) throw new Error("Please ask a question of 3 to 3,000 characters.");
  if (!response.ok) throw new Error("The server had a problem. Please try again.");
  return response.json();
}

export default function App() {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit(text) {
    setQuestion(text);
    setLoading(true);
    setError("");
    setResult(null);
    try {
      setResult(await askApi(text));
    } catch (problem) {
      setError(problem.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main>
      <header>
        <h1>MedCite</h1>
        <p>Answers to health questions, with every sentence traced to a public NIH, CDC or FDA page.</p>
      </header>

      <form
        onSubmit={(event) => {
          event.preventDefault();
          submit(question);
        }}
      >
        <label htmlFor="question">Your question</label>
        <div className="ask">
          <textarea
            id="question"
            value={question}
            rows={1}
            maxLength={3000}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
              event.preventDefault();
              if (!loading && question.trim().length >= 3) submit(question);
            }}
            placeholder="What causes gallstones?"
          />
          <button disabled={loading || question.trim().length < 3}>Ask</button>
        </div>
      </form>

      {!result && !loading && (
        <ul className="examples">
          {EXAMPLES.map((text) => (
            <li key={text}>
              <button onClick={() => submit(text)}>{text}</button>
            </li>
          ))}
        </ul>
      )}

      <div aria-live="polite">
        {loading && <p className="status">Reading the pages and checking the answer…</p>}
        {error && <p className="status error">{error}</p>}
        {result && <Result result={result} />}
      </div>

      <footer>
        General information, not medical advice. The NIH pages were collected before 2019 and may
        be out of date. The medicine pages are US drug labels from July 2026.
      </footer>
    </main>
  );
}

function Result({ result }) {
  const [active, setActive] = useState(null);
  const refs = useRef({});
  const cited = new Set(result.sentences.flatMap((s) => s.citations));
  const answered = result.status === "answered";
  // After an answer, show only what it cites. Otherwise show what was found.
  const shown = answered ? result.passages.filter((p) => cited.has(p.number)) : result.passages;

  function show(number) {
    setActive(number);
    refs.current[number]?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  return (
    <>
      {result.notice && <p className="notice">{result.notice}</p>}
      {result.searched_for && (
        <p className="searched">
          Your message was shortened to: <strong>{result.searched_for}</strong>
        </p>
      )}

      <section className={answered ? "answer" : "answer refused"}>
        {answered ? (
          <p>
            {result.sentences.map((s, i) => (
              <Sentence key={i} sentence={s} onCite={show} />
            ))}
          </p>
        ) : (
          <>
            <p>{result.text}</p>
            {result.reason && <p className="reason">Why: {result.reason}.</p>}
            {result.related && (
              <div className="related">
                <p>
                  The page about{" "}
                  <a href={result.related.url} target="_blank" rel="noreferrer">
                    {result.related.title}
                  </a>{" "}
                  begins like this:
                </p>
                <blockquote>{result.related.text}</blockquote>
              </div>
            )}
          </>
        )}
      </section>

      {result.removed.length > 0 && (
        <details>
          <summary>
            {result.removed.length} drafted {result.removed.length === 1 ? "sentence" : "sentences"}{" "}
            removed by the checks
          </summary>
          <ul>
            {result.removed.map((s, i) => (
              <li key={i}>
                <s>{s.text}</s> ({s.problem})
              </li>
            ))}
          </ul>
        </details>
      )}

      {shown.length > 0 && <h2>{answered ? "Sources" : "Closest pages found"}</h2>}
      <ol className="sources">
        {shown.map((p) => (
          <li
            key={p.number}
            ref={(element) => (refs.current[p.number] = element)}
            className={active === p.number ? "active" : ""}
          >
            <span className="number">{p.number}</span>
            <div>
              <h3>
                <a href={p.url} target="_blank" rel="noreferrer">
                  {p.heading}
                </a>
              </h3>
              <p className="source">
                {p.title}. {p.source}
              </p>
              <p>{p.text}</p>
            </div>
          </li>
        ))}
      </ol>
    </>
  );
}

function Sentence({ sentence, onCite }) {
  // Keep the last word and its citations together, so a citation never starts a line.
  const cut = sentence.text.lastIndexOf(" ") + 1;
  return (
    <>
      {sentence.text.slice(0, cut)}
      <span className="nowrap">
        {sentence.text.slice(cut)}
        {sentence.citations.map((n) => (
          <button key={n} className="cite" aria-label={`Show source ${n}`} onClick={() => onCite(n)}>
            {n}
          </button>
        ))}
      </span>{" "}
    </>
  );
}
