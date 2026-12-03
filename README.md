# Project page

Static project page for *Diffusion Large Language Models as Judges* (EACL 2027).

Preview locally from this folder:

    python3 -m http.server 8080 --bind 127.0.0.1

Then open http://localhost:8080/.

The figures come from the camera-ready paper and are shown as the paper
draws them, animated by `static/js/figures.js`. The page has a light and a
dark theme (`static/js/theme.js`). It is licensed under CC BY-SA 4.0 and
adapts the Nerfies project page. It is set in Helvetica Neue, as installed on
the reader's device; where it is missing, the page uses the free clone in
`static/fonts/`, TeX Gyre Heros with a Medium made from it, under the GUST
Font License (see `static/fonts/LICENSE.txt`).

`index.md` is the page in Markdown, `llms.txt` points AI tools to it and to
the paper, and `sitemap.xml` lists the page and its figures for search
engines. They are generated together with the metadata in the head of
`index.html`. `googlecf54dae457b5dd48.html` verifies the site in Google
Search Console and must stay.
