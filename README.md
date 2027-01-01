# xin-zhao-site

Source for Xin Zhao's personal research website, including papers, code, benchmarks, demos, blog posts, and notes.

Built with [Astro](https://astro.build) and TypeScript as a fully static site. No CMS, database, or backend.

## Develop

Requires Node 22.12 or later.

```sh
npm install
npm run dev      # http://localhost:4321
npm run verify   # formatting check, type check, production build
npm run preview  # serve the production build locally
npm run format   # apply Prettier
```

## Add content

| What                       | Where                                        |
| -------------------------- | -------------------------------------------- |
| Identity, contact, CV link | `src/site.config.ts`                         |
| Project                    | `src/content/projects/<slug>.md`             |
| Publication                | `src/content/publications/<slug>.md`         |
| Bilingual blog post        | `public/blog/<slug>/` and `src/data/blog.ts` |
| Note (Markdown or MDX)     | `src/content/notes/<slug>.md` / `.mdx`       |

Each content collection has a `_template` file to copy. Projects follow **question → what was built → key result → links**; leave `result` out until there is a real one. A project with a Markdown body also gets its own page under `/work/`.

For a bilingual blog post, copy only the public release into `public/blog/<slug>/`, preserving all relative paths. Use `index.html` for Chinese and `en.html` for English. Add the post to the top of `src/data/blog.ts` for the home page, Blog index and sitemap. Everything under `public/` is published, including the original Markdown and downloads. Keep drafts and private files out of this directory.

The two article pages load `../reader.css` and `../reader.js` after their own stylesheet. Production builds insert the Blog index navigation into both entry points. Use `npm run preview` to check the published layout. Keep matching IDs on translated headings so the outline and language switch can follow the reader. Both languages share one GitHub issue. To open comments, register its number under the article slug in `public/blog/reader.js`. An unlisted article makes no requests to GitHub.

- In content collections, `draft: true` shows an entry only in `npm run dev`.
- Sections without published entries are hidden from the navigation.
- For a CV, add `public/cv.pdf` and set `cv: '/cv.pdf'` in `src/site.config.ts`.

While `publications` or `notes` are empty, the build logs "collection is empty" warnings. They are harmless and disappear once the first entry is added.

## Deploy

The build writes static files to `dist/`. Two optional environment variables control URLs:

- `SITE_URL`: public origin, such as `https://example.com`. Enables canonical URLs, the sitemap, and the sitemap line in `robots.txt`.
- `BASE_PATH`: only needed when the site is served under a sub-path, such as a GitHub Pages project site at `/xin-zhao-site`.

**Vercel:** import the repository, keep the Astro framework preset, and set `SITE_URL` in the project's environment variables.

**GitHub Pages** runs [the deployment workflow](.github/workflows/deploy.yml) on pushes to `main`. To preview the same build locally, run `SITE_URL=https://ttoastxin.github.io npm run verify` followed by `npm run preview`. Leave `BASE_PATH` unset for this site.
