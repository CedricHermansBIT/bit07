const course = require("./src/_data/course.json");

module.exports = function (eleventyConfig) {
  // Copy everything under src/assets to _site/assets
  eleventyConfig.addPassthroughCopy({ "src/assets": "assets" });

  // Watch CSS/JS files for changes
  eleventyConfig.addWatchTarget("./src/assets/css/");
  eleventyConfig.addWatchTarget("./src/assets/js/");

  // Chapter helpers: the order in src/_data/course.json drives navigation,
  // the home page cards and the previous/next links.
  const indexOf = (slug) => course.chapters.findIndex((c) => c.slug === slug);
  eleventyConfig.addFilter("chapter", (slug) => course.chapters[indexOf(slug)]);
  eleventyConfig.addFilter("prevChapter", (slug) => {
    const i = indexOf(slug);
    return i > 0 ? course.chapters[i - 1] : undefined;
  });
  eleventyConfig.addFilter("nextChapter", (slug) => {
    const i = indexOf(slug);
    return i >= 0 && i < course.chapters.length - 1 ? course.chapters[i + 1] : undefined;
  });
  eleventyConfig.addFilter("part", (id) => course.parts.find((p) => p.id === id));
  eleventyConfig.addFilter("chaptersInPart", (id) => course.chapters.filter((c) => c.part === id));

  // Rough reading time in minutes, ignoring inline scripts and markup.
  eleventyConfig.addFilter("readingTime", (html) => {
    const text = String(html || "")
      .replace(/<script[\s\S]*?<\/script>/gi, " ")
      .replace(/<style[\s\S]*?<\/style>/gi, " ")
      .replace(/<[^>]+>/g, " ");
    const words = text.split(/\s+/).filter(Boolean).length;
    return Math.max(1, Math.round(words / 200));
  });

  return {
    dir: {
      input: "src",
      output: "_site",
      includes: "_includes",
      layouts: "_layouts",
    },
    templateFormats: ["md", "njk", "html"],
    markdownTemplateEngine: "njk",
    htmlTemplateEngine: "njk",
    pathPrefix: process.env.ELEVENTY_PATH_PREFIX || "/bit07/",
  };
};
