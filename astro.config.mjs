// @ts-check
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import { posts } from './src/data/blog.ts';

// Deployment settings come from the environment so the same source builds for any host:
//   SITE_URL   public origin, e.g. https://example.com (enables canonical URLs and the sitemap)
//   BASE_PATH  sub-path for a GitHub Pages project site, e.g. /xin-zhao-site
const site = process.env.SITE_URL;
const base = process.env.BASE_PATH ?? '/';

// Astro discovers the blog index, but static HTML in public/ has no Astro route.
const customPages = site
  ? posts.flatMap(({ zh, en }) =>
      [zh, en].map((path) => new URL(base.replace(/\/$/, '') + path, site).href),
    )
  : [];

export default defineConfig({
  site,
  base,
  integrations: [mdx(), ...(site ? [sitemap({ customPages })] : [])],
});
