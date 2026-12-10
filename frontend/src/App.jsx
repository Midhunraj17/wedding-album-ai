import { Camera, ScanFace, Images, Sparkles } from "lucide-react";

function App() {
  return (
    <main className="min-h-screen bg-zinc-950 text-white">
      <header className="border-b border-white/10">
        <div className="mx-auto flex max-w-7xl items-center gap-3 px-6 py-5">
          <div className="rounded-xl bg-violet-600 p-2">
            <Camera size={22} />
          </div>

          <div>
            <h1 className="text-lg font-semibold tracking-tight">
              Wedding Album AI
            </h1>
            <p className="text-xs text-zinc-400">
              Intelligent photo organization
            </p>
          </div>
        </div>
      </header>

      <section className="mx-auto max-w-7xl px-6 py-20">
        <div className="mx-auto max-w-3xl text-center">
          <div className="mb-6 inline-flex items-center gap-2 rounded-full border border-violet-500/30 bg-violet-500/10 px-4 py-2 text-sm text-violet-300">
            <Sparkles size={16} />
            AI-powered wedding photo management
          </div>

          <h2 className="text-4xl font-bold tracking-tight sm:text-6xl">
            Every face has a
            <span className="block text-violet-400">
              story to remember.
            </span>
          </h2>

          <p className="mx-auto mt-6 max-w-xl text-base leading-7 text-zinc-400">
            Organize wedding photographs automatically, discover people
            across thousands of photos, and retrieve their memories
            through intelligent face recognition.
          </p>

          <div className="mt-12 grid gap-5 text-left sm:grid-cols-3">
            <Feature
              icon={<Images size={22} />}
              title="Photo Organization"
              description="Upload and organize wedding albums in one place."
            />

            <Feature
              icon={<ScanFace size={22} />}
              title="Face Recognition"
              description="Detect and group appearances of the same person."
            />

            <Feature
              icon={<Sparkles size={22} />}
              title="Smart Retrieval"
              description="Find every photograph associated with a person."
            />
          </div>

          <div className="mt-12 rounded-2xl border border-dashed border-zinc-700 bg-zinc-900/50 p-8">
            <p className="text-sm font-medium text-zinc-300">
              Frontend environment initialized
            </p>
            <p className="mt-2 text-xs text-zinc-500">
              Upload functionality and People Gallery will be implemented
              in upcoming development phases.
            </p>
          </div>
        </div>
      </section>

      <footer className="border-t border-white/10 py-6 text-center text-xs text-zinc-500">
        Wedding Album AI · Built with React and FastAPI
      </footer>
    </main>
  );
}

function Feature({ icon, title, description }) {
  return (
    <div className="rounded-2xl border border-white/10 bg-zinc-900 p-6 transition hover:border-violet-500/40">
      <div className="mb-4 inline-flex rounded-xl bg-violet-500/10 p-3 text-violet-400">
        {icon}
      </div>

      <h3 className="font-semibold">{title}</h3>

      <p className="mt-2 text-sm leading-6 text-zinc-400">
        {description}
      </p>
    </div>
  );
}

export default App;
