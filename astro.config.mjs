// @ts-check
import { readFile, writeFile } from 'node:fs/promises';
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import { posts } from './src/data/blog.ts';

// Deployment settings come from the environment so the same source builds for any host:
//   SITE_URL   public origin, e.g. https://example.com (enables canonical URLs and the sitemap)
//   BASE_PATH  sub-path for a GitHub Pages project site, e.g. /xin-zhao-site
const site = process.env.SITE_URL;
const base = process.env.BASE_PATH ?? '/';

// These pages have to keep their exact filenames and relative links. Add the
// already rendered Blog header (including its menu) only to the published copies.
/** @type {import('astro').AstroIntegration} */
const articleHeader = {
  name: 'article-header',
  hooks: {
    'astro:build:done': async ({ dir }) => {
      const index = await readFile(new URL('blog/index.html', dir), 'utf8');
      const header = index.match(/<header\b[^>]*\bsite-header\b[^>]*>[\s\S]*?<\/header>/)?.[0];
      if (!header?.includes('nav-links')) throw new Error('Missing Blog navigation');
      for (const { zh, en } of posts) {
        for (const path of [zh + 'index.html', en]) {
          const file = new URL('.' + path, dir);
          const html = await readFile(file, 'utf8');
          if (!html.includes('<body>')) throw new Error(`Missing article body in ${path}`);
          await writeFile(
            file,
            html.replace('<body>', () => `<body>\n${header}`),
          );
        }
      }
    },
  },
};

// Astro discovers the blog index, but static HTML in public/ has no Astro route.
const customPages = site
  ? posts.flatMap(({ zh, en }) =>
      [zh, en].map((path) => new URL(base.replace(/\/$/, '') + path, site).href),
    )
  : [];

export default defineConfig({
  site,
  base,
  integrations: [mdx(), articleHeader, ...(site ? [sitemap({ customPages })] : [])],
});
