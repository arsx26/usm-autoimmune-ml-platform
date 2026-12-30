# MyAria-i — Design System (Researcher Dashboard reference)

The single source of truth for the UI enhancement pass. Values are the ones the
**researcher Dashboard** (`src/pages/DashboardPage.jsx`) and its shell
(`DashboardLayout`, `PageHeader`) actually render, reconciled with the formal
tokens in `tailwind.config.js` + `src/index.css`. Use these everywhere so every
page reads as one product.

> Where a page diverges from this, the page is wrong — not this doc. Known
> divergences to fix are listed at the end.

---

## 1. Foundations

### 1.1 Color

**Brand / primary**
| Token | Hex | Use |
|---|---|---|
| `purple-primary` | `#7B5CF0` | primary brand, active states, links, focus |
| `purple-light` | `#A78BFA` | secondary accent, gradients |
| `purple-dim` | `rgba(123,92,240,0.12)` | tinted chips, avatar bg, active-soft |
| deep plum accent | `#5d0696` | top-accent border on attention cards |

**Neutrals / text**
| Token | Hex | Use |
|---|---|---|
| `black-cta` | `#0F0F11` | primary buttons, strongest text |
| heading ink | `#0A0118` / `#1A0633` | page/section titles (Syne) |
| `gray-text` | `#1A1A22` | body text |
| `gray-muted` | `#8585A0` | secondary/caption text, labels |
| `gray-placeholder` | `#ADADC0` | input placeholders |
| `gray-border` | `rgba(0,0,0,0.07)` → use `border-gray-200` | hairlines |

**Surfaces**
| Token | Hex | Use |
|---|---|---|
| page content bg | `#FAFBFC` | the scroll area behind cards (standard) |
| `gray-card` | `#F5F5F7` | soft card surface |
| white | `#FFFFFF` | primary card / table surface |
| `gray-input` | `#EFEFF2` | input fields |
| app shell bg | `#EBEBEE` (`gray-bg`) | outermost body only |

**Status / semantic** (badges use the `*-dim` tint bg + solid text)
| Meaning | Solid | Dim bg |
|---|---|---|
| success / ready | `#16A34A` | `rgba(22,163,74,0.10)` |
| warning / in-progress | `#D97706` | `rgba(217,119,6,0.10)` |
| error / danger | `#DC2626` | `rgba(220,38,38,0.08)` |

**Data-viz / chart accents** (categorical) — keep this order:
`#7B5CF0` (purple) · `#10B981` (emerald) · `#F59E0B` (amber) · `#EF4444` (red) ·
`#3B82F6` (blue) · `#64748B` / `#94A3B8` (slate). See `DESIGN_SYSTEM` + the
`dataviz` skill palette before adding new series colors.

### 1.2 Typography
- **Families:** `font-syne` (Syne) = all headings/titles & numbers-as-hero;
  `font-sans` (DM Sans) = body & UI; `font-display` (Plus Jakarta) = rare display.
- **Weights:** headings `font-bold`; sub-headings/buttons `font-semibold`; body `font-normal`/`font-medium`.
- **Scale actually used (px):**

| Role | Size | Classes |
|---|---|---|
| Page title | 28 | `font-syne text-[28px] font-semibold tracking-tight` |
| Hero number (stat) | 32 / 24 | `font-syne text-[32px] font-bold` |
| Section title | 22 / 24 | `font-syne text-[22px] font-bold` |
| Card heading | 15 / `text-sm` | `font-syne font-bold` |
| Body | `text-sm` (14) | `font-sans` |
| Secondary / caption | 13 / 12 | `text-[13px]` / `text-[12px] text-gray-muted` |
| Micro label / overline | 11 / 10 | `text-[11px] uppercase tracking-wider text-gray-muted` |

### 1.3 Spacing · Radius · Shadow · Motion
- **Spacing tokens:** `xs 6 · sm 10 · md 14 · lg 22 · xl 32 · 2xl 44 · panel 64`. In practice: page padding `p-6`, card padding `p-5`, stacks `space-y-6`, grids `gap-4`/`gap-6`.
- **Radius:** `rounded-card` = **28px** (large surfaces), `rounded-2xl` (standard panels), `rounded-xl` (stat cards / buttons), `rounded-lg` (inputs/controls), `rounded-full` (pills/avatars). Tokens: `sm 8 · md 11 · lg 16 · card 28`.
- **Shadow:** `shadow-sm` (resting cards) → `shadow-lg`/`shadow-card` (hover/elevated). `shadow-btn` for primary CTAs, `shadow-focus-ring` for focus.
- **Motion:** hover lift `hover:-translate-y-1` + `hover:shadow-lg`, `transition-all` ~150ms; `animate-fade-up` for entrance.

### 1.4 Page shell (every researcher page)
```jsx
<DashboardLayout>
  <PageHeader title="…" subtitle="…" user={user} />
  <main className="flex-1 overflow-y-auto p-6" style={{ zoom: 0.78, background: '#FAFBFC' }}>
    <div className="max-w-7xl mx-auto space-y-6">
      …cards…
    </div>
  </main>
</DashboardLayout>
```
- Content zoom is **0.78** platform-wide. Max width **`max-w-7xl mx-auto`**. Background **`#FAFBFC`**.

---

## 2. Components

### 2.1 Cards / boxes
```jsx
/* Standard panel */
<div className="bg-white rounded-2xl border border-gray-200 shadow-sm p-5">…</div>

/* Stat / metric card (hover-lift) */
<div className="bg-white rounded-xl border border-gray-200 shadow-sm hover:shadow-lg hover:-translate-y-1 transition-all p-5">…</div>

/* "Needs attention" card — top accent bar */
<div className="bg-white rounded-xl border border-gray-200 border-t-[3px] border-t-[#5d0696] px-4 py-3.5 shadow-sm hover:shadow-lg transition-all">…</div>

/* Soft large surface (profile, empty states) */
<div className="bg-gray-card rounded-card shadow-card p-8">…</div>
```
Stat card anatomy: overline (`text-[11px] uppercase tracking-wider text-gray-muted`) → hero number (`font-syne text-[32px] font-bold`) → caption (`text-[12px] text-gray-muted`).

### 2.2 Tables — **canonical spec** (use on every data table)
```jsx
<div className="bg-white rounded-2xl border border-gray-200 shadow-sm overflow-hidden">
  <table className="w-full">
    <thead className="bg-gray-50 border-b border-gray-200">
      <tr>
        <th className="px-6 py-3.5 text-left text-xs font-bold text-gray-700 uppercase tracking-wider">Col</th>
        <th className="px-6 py-3.5 text-right text-xs font-bold text-gray-700 uppercase tracking-wider">Actions</th>
      </tr>
    </thead>
    <tbody className="divide-y divide-gray-200">
      <tr className="hover:bg-gray-50 transition-colors">
        <td className="px-6 py-4 text-sm text-gray-900">…</td>
      </tr>
    </tbody>
  </table>
</div>
```
- Header: `bg-gray-50`, `text-xs font-bold text-gray-700 uppercase tracking-wider`.
- Rows: `divide-y divide-gray-200`, `hover:bg-gray-50`, cells `px-6 py-4 text-sm`.
- Numeric/emphasis cell: `font-bold text-purple-primary`. Actions column right-aligned, icon buttons `p-2 rounded-lg hover:bg-gray-50`.

### 2.3 Status badges / pills
```jsx
<span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium
  bg-[rgba(22,163,74,0.10)] text-[#16A34A]">✓ ML-Ready</span>
```
Swap green→amber (`#D97706`) for in-progress, →red (`#DC2626`) for errors. Purple chip: `.badge-purple` (`bg-purple-dim text-purple-primary`).

### 2.4 Buttons
- **Primary (black CTA):** `.btn-primary` — `bg-black-cta text-white font-syne font-semibold rounded-md shadow-btn hover:-translate-y-[1px]`.
- **Primary (purple):** `bg-purple-primary text-white rounded-xl px-5 py-2.5 font-semibold shadow-lg hover:shadow-xl hover:scale-105 transition-all`.
- **Secondary / ghost:** `bg-white border border-gray-200 text-gray-700 rounded-lg px-4 py-2.5 text-sm font-medium hover:bg-gray-50`.
- **Icon button:** `p-2 rounded-lg border border-gray-200 hover:bg-gray-50`.

### 2.5 Tabs (segmented)
- Active: `bg-purple-primary text-white shadow-sm`; inactive: `text-gray-500 hover:bg-gray-100`; count pill: `px-1.5 py-0.5 rounded text-[11px] font-bold` (active `bg-white/20`, inactive `bg-gray-200 text-gray-600`).

### 2.6 Inputs
- `.input-field` — `bg-gray-input border border-transparent rounded-md text-[15px] placeholder:text-gray-placeholder focus:bg-white focus:border-purple-primary focus:shadow-focus-ring`.

### 2.7 Feedback (not alerts)
- Use the `Toast` component (`useToast()` → `showToast('success'|'warning', msg)`), top-right, auto-dismiss. **No `window.alert`.**

---

## 3. Known divergences to fix during the pass
1. **Two table header styles exist** — ML Queue uses `text-xs font-bold text-gray-700`; Registry uses `text-[11px] font-semibold text-gray-500`. → Standardize on §2.2.
2. **Page background** — token `gray-bg #EBEBEE` vs pages use `#FAFBFC`. → Standard is `#FAFBFC` for content areas.
3. **Radius drift** — some cards use `rounded-lg`/`rounded` where §2.1 wants `rounded-2xl`/`rounded-xl`.
4. **Clinician surfaces** intentionally use a lighter, flatter treatment (white header, restrained purple) — keep that restraint; apply this doc's tokens/typography, not the researcher gradients.
