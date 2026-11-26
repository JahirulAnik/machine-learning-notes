import { PageLayout, SharedLayout } from "./quartz/cfg"
import * as Component from "./quartz/components"
import { FileTrieNode } from "./quartz/util/fileTrie"

// Sidebar order: folders first, then the lessons in the order of their "algorithm-NN" tag
// (algorithm-01, algorithm-02, ...), then alphabetically. Pages without such a tag come first.
// Quartz runs this function in the browser, so it must be self-contained (no helper functions).
const lessonOrder = (a: FileTrieNode, b: FileTrieNode): number => {
  if (a.isFolder !== b.isFolder) return a.isFolder ? -1 : 1
  const tagsA: string[] = ((a.data as any) && (a.data as any).tags) || []
  const tagsB: string[] = ((b.data as any) && (b.data as any).tags) || []
  let numA = 0
  let numB = 0
  for (const t of tagsA) {
    const m = /^algorithm-(\d+)$/.exec(t)
    if (m) {
      numA = parseInt(m[1], 10)
      break
    }
  }
  for (const t of tagsB) {
    const m = /^algorithm-(\d+)$/.exec(t)
    if (m) {
      numB = parseInt(m[1], 10)
      break
    }
  }
  if (numA !== numB) return numA - numB
  return a.displayName.localeCompare(b.displayName, undefined, { numeric: true, sensitivity: "base" })
}

// components shared across all pages
export const sharedPageComponents: SharedLayout = {
  head: Component.Head(),
  header: [],
  afterBody: [],
  footer: Component.Footer({
    links: {
      GitHub: "https://github.com/jackyzha0/quartz",
      "Discord Community": "https://discord.gg/cRFFHYye7t",
    },
  }),
}

// components for pages that display a single page (e.g. a single note)
export const defaultContentPageLayout: PageLayout = {
  beforeBody: [
    Component.ConditionalRender({
      component: Component.Breadcrumbs(),
      condition: (page) => page.fileData.slug !== "index",
    }),
    Component.ArticleTitle(),
    Component.ContentMeta(),
    Component.TagList(),
  ],
  left: [
    Component.PageTitle(),
    Component.MobileOnly(Component.Spacer()),
    Component.Flex({
      components: [
        {
          Component: Component.Search(),
          grow: true,
        },
        { Component: Component.Darkmode() },
        { Component: Component.ReaderMode() },
      ],
    }),
    Component.Explorer({ sortFn: lessonOrder }),
  ],
  right: [
    Component.Graph(),
    Component.DesktopOnly(Component.TableOfContents()),
    Component.Backlinks(),
  ],
}

// components for pages that display lists of pages  (e.g. tags or folders)
export const defaultListPageLayout: PageLayout = {
  beforeBody: [Component.Breadcrumbs(), Component.ArticleTitle(), Component.ContentMeta()],
  left: [
    Component.PageTitle(),
    Component.MobileOnly(Component.Spacer()),
    Component.Flex({
      components: [
        {
          Component: Component.Search(),
          grow: true,
        },
        { Component: Component.Darkmode() },
      ],
    }),
    Component.Explorer({ sortFn: lessonOrder }),
  ],
  right: [],
}
