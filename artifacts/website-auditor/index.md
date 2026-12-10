---
layout: post
title: "Website Audit System"
date: 2026-04-07
categories: artifacts
description: "An audit prompt builder: enter a site URL and get a full SEO, design, content and conversion audit prompt to run in an AI assistant."
---

<p><a href="/artifacts/website-auditor/app/"><img src="/assets/images/artifacts/website-auditor.png" alt="Screenshot of Website Audit System" style="max-width:100%;height:auto;border:1px solid #ddd"></a></p>

Website Audit System is a tool for reviewing a business website. I made it on April 7, 2026. You enter a URL and, if you want, a line or two about the business. The audit it asks for covers technical SEO, design and user experience, content and messaging, conversion optimization, and off page and authority signals. Each of those gets a score out of 100, and the report ends with a prioritized action plan that sorts every recommendation by priority, effort and impact.

When I built it, it ran inside Claude and fetched the site itself. That part does not work on this page, because there is no AI behind it. I changed the button so it now builds the complete audit prompt for your URL and context instead. You copy it and paste it into an AI assistant that can browse the web, and the assistant writes the report.

To use it, type the site address, add context such as "local plumbing company in Seattle trying to get more phone leads," press Build Audit Prompt, then press Copy prompt. The more you say about the business, the more specific the recommendations will be.

[Open the prompt builder](/artifacts/website-auditor/app/).

<p><a href="/artifacts/">&larr; All artifacts</a></p>
