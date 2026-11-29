"use client";

import { motion } from "framer-motion";
import { ArrowDown, ArrowRight, ArrowUpRight, AudioLines, CircleDot, MoveUpRight } from "lucide-react";
import Link from "next/link";

export default function HomePage() {
  return (
    <main className="hero-page">
      <div className="hero-media" aria-hidden="true">
        <video className="hero-video" autoPlay muted loop playsInline preload="metadata">
          <source src="/videos/hero-metro.mp4" type="video/mp4" />
        </video>
        <div className="hero-fallback" />
        <div className="hero-shade" />
      </div>

      <motion.header className="hero-nav glass-nav" initial={{ opacity: 0, y: -18 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.8, ease: "easeOut" }}>
        <Link href="/" className="brand brand-on-dark" aria-label="MetroPulse home">
          <span className="brand-mark"><AudioLines size={18} strokeWidth={1.8} /></span>
          <span>metro<span className="brand-light">pulse</span></span>
        </Link>
        <nav className="hero-nav-links" aria-label="Main navigation">
          <a href="#about">The project</a>
          <a href="https://github.com/ShivamKapoor-py/G242-MP197-MLOps" target="_blank" rel="noreferrer">Repository <ArrowUpRight size={13} /></a>
        </nav>
        <Link href="/dashboard" className="nav-enter">Open platform <MoveUpRight size={14} /></Link>
      </motion.header>

      <section className="hero-content" id="about">
        <motion.div className="hero-eyebrow" initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.25, duration: 0.7 }}>
          <span className="eyebrow-line" /> INTELLIGENT TRANSIT · MP197
        </motion.div>
        <motion.h1 initial={{ opacity: 0, y: 28 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.38, duration: 0.9, ease: [0.22, 1, 0.36, 1] }}>
          <span className="hero-title-glass">The city never stops<br />moving<span className="hero-period">.</span></span>
          <span className="hero-title-soft">Understand every movement.</span>
        </motion.h1>
        <motion.p className="hero-copy" initial={{ opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.58, duration: 0.75 }}>
          A clearer view of metro passenger flow, powered by machine learning and a complete MLOps pipeline.
        </motion.p>
        <motion.div className="hero-actions" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.75, duration: 0.7 }}>
          <Link href="/dashboard" className="explore-button">
            <span>Explore dashboard</span><span className="explore-icon"><ArrowRight size={17} /></span>
          </Link>
        </motion.div>
      </section>

      <motion.div className="hero-bottom" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 1.15, duration: 0.8 }}>
        <div className="hero-bottom-note"><span>01</span><span className="bottom-rule" /> A NEW PERSPECTIVE ON URBAN MOVEMENT</div>
        <div className="hero-scroll"><span>ENTER THE EXPERIENCE</span><ArrowDown size={14} /></div>
        <div className="hero-coordinates">MP197 <span>·</span> KOCHI METRO</div>
      </motion.div>
      <div className="hero-orb orb-one" /><div className="hero-orb orb-two" />
    </main>
  );
}
