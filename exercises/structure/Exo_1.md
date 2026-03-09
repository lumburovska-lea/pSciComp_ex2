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


### Your task

Split up the monolithic script into at least 3 scritps.

---

## Extract reusable code

Now that we have multiple scripts that each have a clear purpose, we can move on to factoring potentially reusable code out of the scripts into our code location `src/exollm/`.

You are free to choose how you would like to arrange code residing in your `exollm` package.
However, we recommend that you aggregate code snippets with similar functionality into distinct sub-modules within `src/exollm/`.
If you are unsure you can always use a generic namespace, like `src/exollm/utils.py`.
This can be handy when developing, but it is usually not a great choice if you aim to build a package that should be used by others, as `utils` is not a very distinctive description.

### Your tasks

- Go through each script individually.
- Identify logic, call it "code", inside the script that is, or can be, reused and move it to a module.
- Move all of the "code" into the appropriate locations inside `src/exollm/`.
- Make sure the code remais reachable from the remaining script, you can regularly run `uv sync` and you should have an import statement similar to this somewhere at the top of each script:

  ```python
  # if you have an utils.py:
  from exollm import utils
  ```

- You can test the functionality of your scirpts by running the data retrieval, the training part might take a bit long to run and require a beefy GPU 😅.


---

## Tracking data

In this example we fetch some raw xml file from a government source, process it and store some intemediary data.
The entire volume of this data is considerably small, so we might bind this closely to our repository.

To do so, we are going to attach the raw data direclty to our repository with `git lfs`.
If you are not familiar with `git lfs`, we recommend you check out [the official documentation]() or have a look at the [git Large File Storage](https://t4d-gmbh.github.io/using-git-in-academia/content/git-and-science/source/content/lfs/index.html) section of our "Using Git in Academia" course.

Currenty we create a bunch of `.txt` files, one for each article, that we then use as dataset.
We could just add these `.txt` files, but a bunch of loose `.txt` files is not ideal, neither for training, nor for any HPC cluster shared filestorage system.
To avoid this we are gong to use [`parquet`](https://en.wikipedia.org/wiki/Apache_Parquet) (which is certainly an overkill for a dataset this small!) and create a properly formated dataset that we then store under `data/iterim` and also track by `git lfs`.

### Your tasks

- Fetch the raw xml file, store it under `data/raw` and add it to your repository usign `git lfs`.
- Document in the `data/README.md` when exactly you retrieved the raw xml data.
- Convert the content into single `.txt` files, one for each article, and store them under `data/interim/`.
- Now we can create our parquet dataset.
  Lukily, converting a bunch of `.txt` files to parquet is a straight forward task, using the `datasets` package:

  ```python
  from datasets import load_dataset
  from pathlib import Path
  
  # The directory containing the fragmented .txt files is defined.
  DATA_DIR = Path("./data/interim")
  
  # The fragmented files are aggregated into a unified Arrow dataset in RAM.
  raw_dataset = load_dataset(
      "text",
      data_files=str(DATA_DIR / "*.txt"),
      split="train"
  )
  
  # The unified dataset is serialized to disk in the optimized Parquet format.
  PARQUET_OUT_PATH = Path("./data/processed/obligationenrecht_corpus.parquet")
  raw_dataset.to_parquet(PARQUET_OUT_PATH)
  ```
  Switching to using the `parquet` dataset is as easy as:
  ```diff
  raw_dataset = load_dataset(
  -    "text",
  -    data_files=str(DATA_DIR / "*.txt"),
  +    "parquet",
  +    data_files=str(DATA_DIR / "*.parquet"),
       split="train",
       cache_dir=HF_CACHE_DIR
  )
  ```

- Once you have created the parquet file under `data/interim/` go ahead and add it to the repository via `git lfs`.
  

> [!NOTE]
> If you identify a block of code it might be a good approach to wrap it into a function.
> This does not just allow you to re-use that code snipped eventually, if primarily forces you the clearly understand what input this code snipped needs and what resulting output (if any) it produces.  
> _Wrapping blocks of code into functions is not just good for code desing it is also good for your understanding of the task at hand!_


> [!WARNING]
> Keep in mind to maintain the separation of concerns from the previous exercise — config, environment, data, and code each stay in their own place.

