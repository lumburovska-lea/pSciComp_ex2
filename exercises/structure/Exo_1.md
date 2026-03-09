# Struct E1: Refactor Codebase

In [/scripts/drafts/first_round.py](../../scripts/drafts/first_round.py) you find a "full" QLoRA training implementation for the Apertus 7B model training on articles from the [Swiss Code of Obligations](https://www.fedlex.admin.ch/eli/cc/27/317_321_377/en).

While the script is functional it performs all the steps of such a project in one go.

This is something you should be able to identify as potentially bad design and this exercise is about fixing it.

Recall that having a genuine project structure drastically facilitates orientation inside a project making life easier for you, and others, to work on it.

Our focus here is the extractions and proper separation of code from the monolithic script we face.

## Splitting up

We recommend you get started by identifying first the different tasks that are performed in the script and separate the into individual scripts in order to create several small problems that you can face individually, instead of one big one.

In particular look for the following tasks:

**📥 Data retrieval**  
Download / fetch the raw corpus.

**🧹 Preprocessing**  
Turn raw data into clean text files (`data/interim/`).

**🏋️ Training**  
Load model, tokenize, train, save adapter.


### Your tasks
- ...

---

## Extract reusable code

Now that we have multiple scripts that each have a clear purpose, we can move on to factoring potentially reusable code out of the scripts into our code location `src/exollm/`.

You are free to choose how you would like to arrange code residing in your `exollm` package.
However, we recommend that you aggregate code snippets with similar functionality into distinct sub-modules within `src/exollm/`.
If you are unsure you can always use a generic namespace, like `src/exollm/utils.py`.
This can be handy when developing, but it is usually not a great choice if you aim to build a package that should be used by others, as `utils` is not a very distinctive description.

### Your tasks

- Go through each script individually.
- Identify logic inside the script that is or can be reused and move it to a module.
- ...

> [!NOTE]
> If you identify a block of code it might be a good approach to wrap it into a function.
> This does not just allow you to re-use that code snipped eventually, if primarily forces you the clearly understand what input this code snipped needs and what resulting output (if any) it produces.  
> _Wrapping blocks of code into functions is not just good for code desing it is also good for your understanding of the task at hand!_

::::{grid} 2
:gutter: 2

:::{grid-item-card} 🚀 `scripts/`
Orchestration only — parse config, call functions, save outputs.
:::
:::{grid-item-card} 🧠 `src/apertusor/`
Reusable building blocks: model loading, tokenization helpers, data utilities.
:::
::::

> [!WARNING]
> Keep in mind to maintain the separation of concerns from the previous exercise — config, environment, data, and code each stay in their own place.

