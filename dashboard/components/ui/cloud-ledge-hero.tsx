"use client";

const IMAGE_BASE = "https://kedhar-components.pages.dev/cloud-ledge-hero/";

export default function CloudLedgeHero() {
  return (
    <section className="landing-hero" aria-labelledby="hero-title">
      <div
        className="hero-sky"
        style={{ backgroundImage: `url("${IMAGE_BASE}sky.webp")` }}
        aria-hidden="true"
      />
      <div className="hero-mist" aria-hidden="true" />
      <div className="hero-shade" aria-hidden="true" />
      <div
        className="hero-cliff"
        style={{ backgroundImage: `url("${IMAGE_BASE}cliff.webp")` }}
        aria-hidden="true"
      />

      <nav className="hero-nav" aria-label="Main navigation">
        <a className="hero-brand" href="/" aria-label="PatchScope home">
          <span className="hero-brand-mark" aria-hidden="true">P</span>
          <span>PatchScope</span>
        </a>
        <a className="hero-nav-button" href="#analysis">
          Analysis <span aria-hidden="true">↗</span>
        </a>
      </nav>

      <div className="hero-copy">
        <p className="hero-eyebrow">Code changes, in a new light</p>
        <h1 id="hero-title">PatchScope</h1>
        <p className="hero-description">
          Explore the signals inside a change before it moves forward.
        </p>
        <a className="hero-cta" href="#analysis">
          Analyze a diff <span aria-hidden="true">→</span>
        </a>
      </div>

      <div className="hero-footer" aria-hidden="true">
        <span>◉ &nbsp; Code review, with context</span>
        <span>Diff signals <i /> Function analysis</span>
      </div>

    </section>
  );
}
