/*
 * The HNSW build happens in two phases:
 *
 * 1. In-memory phase
 *
 * In this first phase, the graph is held completely in memory. When the graph
 * is fully built, or we run out of memory reserved for the build (determined
 * by maintenance_work_mem), we materialize the graph to disk (see
 * FlushPages()), and switch to the on-disk phase.
 *
 * In a parallel build, a large contiguous chunk of shared memory is allocated
 * to hold the graph. Each worker process has its own HnswBuildState struct in
 * private memory, which contains information that doesn't change throughout
 * the build, and pointers to the shared structs in shared memory. The shared
 * memory area is mapped to a different address in each worker process, and
 * 'HnswBuildState.hnswarea' points to the beginning of the shared area in the
 * worker process's address space. All pointers used in the graph are
 * "relative pointers", stored as an offset from 'hnswarea'.
 *
 * Each element is protected by an LWLock. It must be held when reading or
 * modifying the element's neighbors or 'heaptids'.
 *
 * In a non-parallel build, the graph is held in backend-private memory. All
 * the elements are allocated in a dedicated memory context, 'graphCtx', and
 * the pointers used in the graph are regular pointers.
 *
 * 2. On-disk phase
 *
 * In the on-disk phase, the index is built by inserting each vector to the
 * index one by one, just like on INSERT. The only difference is that we don't
 * WAL-log the individual inserts. If the graph fit completely in memory and
 * was fully built in the in-memory phase, the on-disk phase is skipped.
 *
 * After we have finished building the graph, we perform one more scan through
 * the index and write all the pages to the WAL.
 */
#include "postgres.h"

#include <math.h>

#include "access/parallel.h"
#include "access/table.h"
#include "access/tableam.h"
#include "access/xact.h"
#include "access/xloginsert.h"
#include "catalog/index.h"
#include "catalog/pg_type_d.h"
#include "commands/progress.h"
#include "hnsw.h"
#include "miscadmin.h"
#include "optimizer/optimizer.h"
#include "storage/bufmgr.h"
#include "storage/lmgr.h"
#include "tcop/tcopprot.h"
#include "utils/datum.h"
#include "utils/memutils.h"

#if PG_VERSION_NUM >= 140000
#include "utils/backend_progress.h"
#else
#include "pgstat.h"
#endif

#if PG_VERSION_NUM >= 140000
#include "utils/backend_status.h"
#include "utils/wait_event.h"
#endif

#define PARALLEL_KEY_HNSW_SHARED		UINT64CONST(0xA000000000000001)
#define PARALLEL_KEY_HNSW_AREA			UINT64CONST(0xA000000000000002)
#define PARALLEL_KEY_QUERY_TEXT			UINT64CONST(0xA000000000000003)
#define PARALLEL_KEY_HNSW_SHARED_MULTI	UINT64CONST(0xA000000000000004)

/*
 * Create the metapage
 */
static void
CreateMetaPage(HnswBuildState * buildstate)
{
	Relation	index = buildstate->index;
	ForkNumber	forkNum = buildstate->forkNum;
	Buffer		buf;
	Page		page;
	HnswMetaPage metap;

	buf = HnswNewBuffer(index, forkNum);
	page = BufferGetPage(buf);
	HnswInitPage(buf, page);

	/* Set metapage data */
	metap = HnswPageGetMeta(page);
	metap->magicNumber = HNSW_MAGIC_NUMBER;
	metap->version = HNSW_VERSION;
	metap->dimensions = buildstate->dimensions;
	metap->m = buildstate->m;
	metap->efConstruction = buildstate->efConstruction;
	metap->entryBlkno = InvalidBlockNumber;
	metap->entryOffno = InvalidOffsetNumber;
	metap->entryLevel = -1;
	metap->insertPage = InvalidBlockNumber;
	((PageHeader) page)->pd_lower =
		((char *) metap + sizeof(HnswMetaPageData)) - (char *) page;

	MarkBufferDirty(buf);
	UnlockReleaseBuffer(buf);
}
/* todo dkx 不可删  关键点：buildstate 只是提供要写进去的值；覆盖发生是因为写目标（metapage block）是同一个。
 * buf = HnswNewBuffer(index, forkNum);
 * 这会在 index 文件里分配一个新 page（block）并返回 buffer
 * 对于 HNSW 来说，第一次分配的 page 就是 metapage（通常就是 block 0 / HNSW_METAPAGE_BLKNO）
 * 如果你在一个索引构建里调用两次 CreateMetaPage(bs)
 * 第一次：分配了 block0，并写入 col0 的 meta
 * 第二次：仍然会写 metapage block0（因为你的实现就是“写 metapage”，它没有“为第二列开一个新的 metapage block”的概念）
 */
static void
CreateMetaPageMulti(HnswBuildStateMulti *mstate)
{
    Relation    index = mstate->index;
    ForkNumber  forkNum = mstate->forkNum;
    Buffer      buf;
    Page        page;

    buf = HnswNewBuffer(index, forkNum);
    page = BufferGetPage(buf);
    HnswInitPage(buf, page);

    /* nkeys 只允许 1 或 2（因为你 multi 结构 graphs[2] 写死了） */
    if (mstate->nkeys == 1)
    {
        /* ---- 写旧单列 metapage（完全复用原 CreateMetaPage 逻辑） ---- */
        HnswBuildState *bs0 = &mstate->cols[0];
        HnswMetaPage    metap = HnswPageGetMeta(page);

        metap->magicNumber    = HNSW_MAGIC_NUMBER;
        metap->version        = HNSW_VERSION;
        metap->dimensions     = bs0->dimensions;
        metap->m              = bs0->m;
        metap->efConstruction = bs0->efConstruction;
        metap->entryBlkno     = InvalidBlockNumber;
        metap->entryOffno     = InvalidOffsetNumber;
        metap->entryLevel     = -1;
        metap->insertPage     = InvalidBlockNumber;

        ((PageHeader) page)->pd_lower =
            ((char *) metap + sizeof(HnswMetaPageData)) - (char *) page;

        MarkBufferDirty(buf);
        UnlockReleaseBuffer(buf);
        return;
    }
    else if (mstate->nkeys == 2)
    {
        /* ---- 写新多列 metapage ---- */
        HnswMetaPageMulti meta = HnswPageGetMetaMulti(page);

        meta->magicNumber = HNSW_MAGIC_NUMBER;
        meta->version     = HNSW_VERSION_MULTI;
        meta->numGraphs   = 2;
        meta->reserved    = 0;
        meta->headPages[0] = InvalidBlockNumber;
        meta->headPages[1] = InvalidBlockNumber;

        /* graph 0 */
        {
            HnswBuildState   *bs = &mstate->cols[0];
            HnswMetaPageData *g  = &meta->graphs[0];

        	g->magicNumber    = HNSW_MAGIC_NUMBER;  /* 冗余字段，但写上更清晰 */
        	g->version        = HNSW_VERSION;       /* 建议用“单列版本号”，表示每个 graph 槽位复用旧结构 */
            g->dimensions     = bs->dimensions;
            g->m              = bs->m;
            g->efConstruction = bs->efConstruction;
            g->entryBlkno     = InvalidBlockNumber;
            g->entryOffno     = InvalidOffsetNumber;
            g->entryLevel     = -1;
            g->insertPage     = InvalidBlockNumber;
        }

        /* graph 1 */
        {
            HnswBuildState   *bs = &mstate->cols[1];
            HnswMetaPageData *g  = &meta->graphs[1];

        	g->magicNumber    = HNSW_MAGIC_NUMBER;  /* 冗余字段，但写上更清晰 */
        	g->version        = HNSW_VERSION;       /* 建议用“单列版本号”，表示每个 graph 槽位复用旧结构 */
            g->dimensions     = bs->dimensions;
            g->m              = bs->m;
            g->efConstruction = bs->efConstruction;
            g->entryBlkno     = InvalidBlockNumber;
            g->entryOffno     = InvalidOffsetNumber;
            g->entryLevel     = -1;
            g->insertPage     = InvalidBlockNumber;
        }

        ((PageHeader) page)->pd_lower =
            ((char *) meta + sizeof(HnswMetaPageDataMulti)) - (char *) page;

        MarkBufferDirty(buf);
        UnlockReleaseBuffer(buf);
        return;
    }

    /* 其它情况：直接不支持 */
    ereport(ERROR,
            (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
             errmsg("hnsw multi metapage only supports 1 or 2 index columns (got %d)", mstate->nkeys)));
}


/*
 * Allocate a new index buffer while holding the relation extension lock so
 * concurrent on-disk inserts on another graph cannot race with flush writes.
 */
static Buffer
HnswBuildNewBuffer(Relation index, ForkNumber forkNum)
{
	Buffer		buf;

	LockRelationForExtension(index, ExclusiveLock);
	buf = HnswNewBuffer(index, forkNum);
	UnlockRelationForExtension(index, ExclusiveLock);
	return buf;
}

/*
 * Add a new page
 */
static void
HnswBuildAppendPage(Relation index, Buffer *buf, Page *page, ForkNumber forkNum)
{
	/* Add a new page */
	Buffer		newbuf = HnswBuildNewBuffer(index, forkNum);

	/* Update previous page */
	HnswPageGetOpaque(*page)->nextblkno = BufferGetBlockNumber(newbuf);

	/* Commit */
	MarkBufferDirty(*buf);
	UnlockReleaseBuffer(*buf);

	/* Can take a while, so ensure we can interrupt */
	/* Needs to be called when no buffer locks are held */
	LockBuffer(newbuf, BUFFER_LOCK_UNLOCK);
	CHECK_FOR_INTERRUPTS();
	LockBuffer(newbuf, BUFFER_LOCK_EXCLUSIVE);

	/* Prepare new page */
	*buf = newbuf;
	*page = BufferGetPage(*buf);
	HnswInitPage(*buf, *page);
}

/*
 * Create graph pages
 */
static void
CreateGraphPages(HnswBuildState * buildstate)
{
	Relation	index = buildstate->index;
	ForkNumber	forkNum = buildstate->forkNum;
	Size		maxSize;
	HnswElementTuple etup;
	HnswNeighborTuple ntup;
	BlockNumber insertPage;
	HnswElement entryPoint;
	Buffer		buf;
	Page		page;
	HnswElementPtr iter = buildstate->graph->head;
	char	   *base = buildstate->hnswarea;

	/* Calculate sizes */
	maxSize = HNSW_MAX_SIZE;

	/* Allocate once */
	etup = palloc0(HNSW_TUPLE_ALLOC_SIZE);
	ntup = palloc0(HNSW_TUPLE_ALLOC_SIZE);

	/* Prepare first page */
	buf = HnswNewBuffer(index, forkNum);
	page = BufferGetPage(buf);
	HnswInitPage(buf, page);

	while (!HnswPtrIsNull(base, iter))
	{
		HnswElement element = HnswPtrAccess(base, iter);
		Size		etupSize;
		Size		ntupSize;
		Size		combinedSize;
		Pointer		valuePtr = HnswPtrAccess(base, element->value);

		/* Update iterator */
		iter = element->next;

		/* Zero memory for each element */
		MemSet(etup, 0, HNSW_TUPLE_ALLOC_SIZE);

		/* Calculate sizes */
		etupSize = HNSW_ELEMENT_TUPLE_SIZE(VARSIZE_ANY(valuePtr));
		ntupSize = HNSW_NEIGHBOR_TUPLE_SIZE(element->level, buildstate->m);
		combinedSize = etupSize + ntupSize + sizeof(ItemIdData);

		/* Initial size check */
		if (etupSize > HNSW_TUPLE_ALLOC_SIZE)
			ereport(ERROR,
					(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
					 errmsg("index tuple too large")));

		HnswSetElementTuple(base, etup, element);

		/* Keep element and neighbors on the same page if possible */
		if (PageGetFreeSpace(page) < etupSize || (combinedSize <= maxSize && PageGetFreeSpace(page) < combinedSize))
			HnswBuildAppendPage(index, &buf, &page, forkNum);

		/* Calculate offsets */
		element->blkno = BufferGetBlockNumber(buf);
		element->offno = OffsetNumberNext(PageGetMaxOffsetNumber(page));
		if (combinedSize <= maxSize)
		{
			element->neighborPage = element->blkno;
			element->neighborOffno = OffsetNumberNext(element->offno);
		}
		else
		{
			element->neighborPage = element->blkno + 1;
			element->neighborOffno = FirstOffsetNumber;
		}

		ItemPointerSet(&etup->neighbortid, element->neighborPage, element->neighborOffno);

		/* Add element */
		if (PageAddItem(page, (Item) etup, etupSize, InvalidOffsetNumber, false, false) != element->offno)
			elog(ERROR, "failed to add index item to \"%s\"", RelationGetRelationName(index));

		/* Add new page if needed */
		if (PageGetFreeSpace(page) < ntupSize)
			HnswBuildAppendPage(index, &buf, &page, forkNum);

		/* Add placeholder for neighbors */
		if (PageAddItem(page, (Item) ntup, ntupSize, InvalidOffsetNumber, false, false) != element->neighborOffno)
			elog(ERROR, "failed to add index item to \"%s\"", RelationGetRelationName(index));
	}

	insertPage = BufferGetBlockNumber(buf);

	/* Commit */
	MarkBufferDirty(buf);
	UnlockReleaseBuffer(buf);

	entryPoint = HnswPtrAccess(base, buildstate->graph->entryPoint);
	HnswUpdateMetaPage(index, HNSW_UPDATE_ENTRY_ALWAYS, entryPoint, insertPage, forkNum, true);

	pfree(etup);
	pfree(ntup);
}

static void
CreateGraphPagesColumn(HnswBuildState *buildstate, int col)
{
    Relation     index = buildstate->index;
    ForkNumber   forkNum = buildstate->forkNum;
    Size         maxSize;
    HnswElementTuple etup;
    HnswNeighborTuple ntup;
    BlockNumber  headPage;
    BlockNumber  insertPage;
    HnswElement  entryPoint;
    Buffer       buf;
    Page         page;
    HnswElementPtr iter = buildstate->graph->head;
    char        *base = buildstate->hnswarea;

    maxSize = HNSW_MAX_SIZE;

    etup = palloc0(HNSW_TUPLE_ALLOC_SIZE);
    ntup = palloc0(HNSW_TUPLE_ALLOC_SIZE);

    buf = HnswBuildNewBuffer(index, forkNum);
    headPage = BufferGetBlockNumber(buf);
    page = BufferGetPage(buf);
    HnswInitPage(buf, page);

    while (!HnswPtrIsNull(base, iter))
    {
        HnswElement element = HnswPtrAccess(base, iter);
        Size        etupSize;
        Size        ntupSize;
        Size        combinedSize;
        Pointer     valuePtr = HnswPtrAccess(base, element->value);

        iter = element->next;

        MemSet(etup, 0, HNSW_TUPLE_ALLOC_SIZE);

        etupSize = HNSW_ELEMENT_TUPLE_SIZE(VARSIZE_ANY(valuePtr));
        ntupSize = HNSW_NEIGHBOR_TUPLE_SIZE(element->level, buildstate->m);
        combinedSize = etupSize + ntupSize + sizeof(ItemIdData);

        if (etupSize > HNSW_TUPLE_ALLOC_SIZE)
            ereport(ERROR,
                    (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                     errmsg("index tuple too large")));

        HnswSetElementTuple(base, etup, element);

        if (PageGetFreeSpace(page) < etupSize ||
            (combinedSize <= maxSize && PageGetFreeSpace(page) < combinedSize))
            HnswBuildAppendPage(index, &buf, &page, forkNum);

        element->blkno = BufferGetBlockNumber(buf);
        element->offno = OffsetNumberNext(PageGetMaxOffsetNumber(page));
        if (combinedSize <= maxSize)
        {
            element->neighborPage  = element->blkno;
            element->neighborOffno = OffsetNumberNext(element->offno);

            ItemPointerSet(&etup->neighbortid, element->neighborPage, element->neighborOffno);

            if (PageAddItem(page, (Item) etup, etupSize, InvalidOffsetNumber, false, false) != element->offno)
                elog(ERROR, "failed to add index item to \"%s\"", RelationGetRelationName(index));

            if (PageAddItem(page, (Item) ntup, ntupSize, InvalidOffsetNumber, false, false) != element->neighborOffno)
                elog(ERROR, "failed to add index item to \"%s\"", RelationGetRelationName(index));
        }
        else
        {
            /*
             * Element and neighbor tuples do not fit on the same page.
             * Allocate the neighbor page before inserting etup so neighbortid
             * records the exact block number even when another graph extends
             * the index relation concurrently during parallel selective flush.
             */
            Buffer      nbuf = HnswBuildNewBuffer(index, forkNum);
            Page        npage = BufferGetPage(nbuf);

            HnswInitPage(nbuf, npage);
            HnswPageGetOpaque(page)->nextblkno = BufferGetBlockNumber(nbuf);

            element->neighborPage  = BufferGetBlockNumber(nbuf);
            element->neighborOffno = FirstOffsetNumber;
            ItemPointerSet(&etup->neighbortid, element->neighborPage, element->neighborOffno);

            if (PageAddItem(page, (Item) etup, etupSize, InvalidOffsetNumber, false, false) != element->offno)
                elog(ERROR, "failed to add index item to \"%s\"", RelationGetRelationName(index));

            MarkBufferDirty(buf);
            UnlockReleaseBuffer(buf);

            LockBuffer(nbuf, BUFFER_LOCK_UNLOCK);
            CHECK_FOR_INTERRUPTS();
            LockBuffer(nbuf, BUFFER_LOCK_EXCLUSIVE);

            buf = nbuf;
            page = npage;

            if (PageAddItem(page, (Item) ntup, ntupSize, InvalidOffsetNumber, false, false) != element->neighborOffno)
                elog(ERROR, "failed to add index item to \"%s\"", RelationGetRelationName(index));
        }
    }

    insertPage = BufferGetBlockNumber(buf);

    MarkBufferDirty(buf);
    UnlockReleaseBuffer(buf);

    entryPoint = HnswPtrAccess(base, buildstate->graph->entryPoint);

    HnswInitMetaPageColumn(index, col, entryPoint, headPage, insertPage, forkNum);

    pfree(etup);
    pfree(ntup);
}


/*
 * Write neighbor tuples
 */
static void
WriteNeighborTuples(HnswBuildState * buildstate)
{
	Relation	index = buildstate->index;
	ForkNumber	forkNum = buildstate->forkNum;
	int			m = buildstate->m;
	HnswElementPtr iter = buildstate->graph->head;
	char	   *base = buildstate->hnswarea;
	HnswNeighborTuple ntup;

	/* Allocate once */
	ntup = palloc0(HNSW_TUPLE_ALLOC_SIZE);

	while (!HnswPtrIsNull(base, iter))
	{
		HnswElement element = HnswPtrAccess(base, iter);
		Buffer		buf;
		Page		page;
		Size		ntupSize = HNSW_NEIGHBOR_TUPLE_SIZE(element->level, m);

		/* Update iterator */
		iter = element->next;

		/* Zero memory for each element */
		MemSet(ntup, 0, HNSW_TUPLE_ALLOC_SIZE);

		/* Can take a while, so ensure we can interrupt */
		/* Needs to be called when no buffer locks are held */
		CHECK_FOR_INTERRUPTS();

		buf = ReadBufferExtended(index, forkNum, element->neighborPage, RBM_NORMAL, NULL);
		LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
		page = BufferGetPage(buf);

		HnswSetNeighborTuple(base, ntup, element, m);

		if (!PageIndexTupleOverwrite(page, element->neighborOffno, (Item) ntup, ntupSize))
			elog(ERROR, "failed to add index item to \"%s\"", RelationGetRelationName(index));

		/* Commit */
		MarkBufferDirty(buf);
		UnlockReleaseBuffer(buf);
	}

	pfree(ntup);
}

/*
 * Flush pages
 */
static void
FlushPages(HnswBuildState * buildstate)
{
#ifdef HNSW_MEMORY
	elog(INFO, "memory: %zu MB", buildstate->graph->memoryUsed / (1024 * 1024));
#endif

	CreateMetaPage(buildstate);
	CreateGraphPages(buildstate);
	WriteNeighborTuples(buildstate);

	buildstate->graph->flushed = true;
	MemoryContextReset(buildstate->graphCtx);
}

static void
FlushPagesColumn(HnswBuildState *buildstate, int col)
{
#ifdef HNSW_MEMORY
	elog(INFO, "memory col%d: %zu MB", col + 1,
		 buildstate->graph->memoryUsed / (1024 * 1024));
#endif

	CreateGraphPagesColumn(buildstate, col);
	WriteNeighborTuples(buildstate);

	buildstate->graph->flushed = true;
	if (buildstate->graphCtx != NULL)
	{
		MemoryContextDelete(buildstate->graphCtx);
		buildstate->graphCtx = NULL;
	}
}

static bool
AddDuplicateInMemory(HnswElement element, HnswElement dup)
{
	LWLockAcquire(&dup->lock, LW_EXCLUSIVE);

	if (dup->heaptidsLength == HNSW_HEAPTIDS)
	{
		LWLockRelease(&dup->lock);
		return false;
	}

	HnswAddHeapTid(dup, &element->heaptids[0]);

	LWLockRelease(&dup->lock);

	return true;
}

/*
 * Find duplicate element
 */
static bool
FindDuplicateInMemory(char *base, HnswElement element)
{
	HnswNeighborArray *neighbors = HnswGetNeighbors(base, element, 0);
	Datum		value = HnswGetValue(base, element);

	for (int i = 0; i < neighbors->length; i++)
	{
		HnswCandidate *neighbor = &neighbors->items[i];
		HnswElement neighborElement = HnswPtrAccess(base, neighbor->element);
		Datum		neighborValue = HnswGetValue(base, neighborElement);

		/* Exit early since ordered by distance */
		if (!datumIsEqual(value, neighborValue, false, -1))
			return false;

		/* Check for space */
		if (AddDuplicateInMemory(element, neighborElement))
			return true;
	}

	return false;
}

/*
 * Add to element list
 */
static void
AddElementInMemory(char *base, HnswGraph * graph, HnswElement element)
{
	SpinLockAcquire(&graph->lock);
	element->next = graph->head;
	HnswPtrStore(base, graph->head, element);
	SpinLockRelease(&graph->lock);
}

/*
 * Update neighbors
 */
static void
UpdateNeighborsInMemory(char *base, HnswSupport * support, HnswElement e, int m)
{
	for (int lc = e->level; lc >= 0; lc--)
	{
		int			lm = HnswGetLayerM(m, lc);
		Size		neighborsSize = HNSW_NEIGHBOR_ARRAY_SIZE(lm);
		HnswNeighborArray *neighbors = palloc(neighborsSize);

		/* Copy neighbors to local memory */
		LWLockAcquire(&e->lock, LW_SHARED);
		memcpy(neighbors, HnswGetNeighbors(base, e, lc), neighborsSize);
		LWLockRelease(&e->lock);

		for (int i = 0; i < neighbors->length; i++)
		{
			HnswCandidate *hc = &neighbors->items[i];
			HnswElement neighborElement = HnswPtrAccess(base, hc->element);

			/* Keep scan-build happy on Mac x86-64 */
			Assert(neighborElement);

			LWLockAcquire(&neighborElement->lock, LW_EXCLUSIVE);
			HnswUpdateConnection(base, HnswGetNeighbors(base, neighborElement, lc), e, hc->distance, lm, NULL, NULL, support);
			LWLockRelease(&neighborElement->lock);
		}
	}
}

/*
 * Update graph in memory
 */
static void
UpdateGraphInMemory(HnswSupport * support, HnswElement element, int m, int efConstruction, HnswElement entryPoint, HnswBuildState * buildstate)
{
	HnswGraph  *graph = buildstate->graph;
	char	   *base = buildstate->hnswarea;

	/* Look for duplicate */
	if (FindDuplicateInMemory(base, element))
		return;

	/* Add element */
	AddElementInMemory(base, graph, element);

	/* Update neighbors */
	UpdateNeighborsInMemory(base, support, element, m);

	/* Update entry point if needed (already have lock) */
	if (entryPoint == NULL || element->level > entryPoint->level)
		HnswPtrStore(base, graph->entryPoint, element);
}

/*
 * Insert tuple in memory
 */
static void
InsertTupleInMemory(HnswBuildState * buildstate, HnswElement element)
{
	HnswGraph  *graph = buildstate->graph;
	HnswSupport *support = &buildstate->support;
	HnswElement entryPoint;
	LWLock	   *entryLock = &graph->entryLock;
	LWLock	   *entryWaitLock = &graph->entryWaitLock;
	int			efConstruction = buildstate->efConstruction;
	int			m = buildstate->m;
	char	   *base = buildstate->hnswarea;

	/* Wait if another process needs exclusive lock on entry lock */
	LWLockAcquire(entryWaitLock, LW_EXCLUSIVE);
	LWLockRelease(entryWaitLock);

	/* Get entry point */
	LWLockAcquire(entryLock, LW_SHARED);
	entryPoint = HnswPtrAccess(base, graph->entryPoint);

	/* Prevent concurrent inserts when likely updating entry point */
	if (entryPoint == NULL || element->level > entryPoint->level)
	{
		/* Release shared lock */
		LWLockRelease(entryLock);

		/* Tell other processes to wait and get exclusive lock */
		LWLockAcquire(entryWaitLock, LW_EXCLUSIVE);
		LWLockAcquire(entryLock, LW_EXCLUSIVE);
		LWLockRelease(entryWaitLock);

		/* Get latest entry point after lock is acquired */
		entryPoint = HnswPtrAccess(base, graph->entryPoint);
	}

	/* Find neighbors for element */
	HnswFindElementNeighbors(base, element, entryPoint, NULL, support, m, efConstruction, false);

	/* Update graph in memory */
	UpdateGraphInMemory(support, element, m, efConstruction, entryPoint, buildstate);

	/* Release entry lock */
	LWLockRelease(entryLock);
}

/*
 * Insert tuple
 */
static bool
InsertTuple(Relation index, Datum *values, bool *isnull, ItemPointer heaptid, HnswBuildState * buildstate)
{
	HnswGraph  *graph = buildstate->graph;
	HnswElement element;
	HnswAllocator *allocator = &buildstate->allocator;
	HnswSupport *support = &buildstate->support;
	Size		valueSize;
	Pointer		valuePtr;
	LWLock	   *flushLock = &graph->flushLock;
	char	   *base = buildstate->hnswarea;
	Datum		value;

	/* Form index value */
	if (!HnswFormIndexValue(&value, values, isnull, buildstate->typeInfo, support))
		return false;

	/* Get datum size */
	valueSize = VARSIZE_ANY(DatumGetPointer(value));

	/* Ensure graph not flushed when inserting */
	LWLockAcquire(flushLock, LW_SHARED);

	/* Are we in the on-disk phase? */
	if (graph->flushed)
	{
		LWLockRelease(flushLock);

		return HnswInsertTupleOnDisk(index, support, value, heaptid, true);
	}

	/*
	 * In a parallel build, the HnswElement is allocated from the shared
	 * memory area, so we need to coordinate with other processes.
	 */
	LWLockAcquire(&graph->allocatorLock, LW_EXCLUSIVE);

	/*
	 * Check that we have enough memory available for the new element now that
	 * we have the allocator lock, and flush pages if needed.
	 */
	if (graph->memoryUsed >= graph->memoryTotal)
	{
		LWLockRelease(&graph->allocatorLock);

		LWLockRelease(flushLock);
		LWLockAcquire(flushLock, LW_EXCLUSIVE);

		if (!graph->flushed)
		{
			ereport(NOTICE,
					(errmsg("hnsw graph no longer fits into maintenance_work_mem after " INT64_FORMAT " tuples", (int64) graph->indtuples),
					 errdetail("Building will take significantly more time."),
					 errhint("Increase maintenance_work_mem to speed up builds.")));

			FlushPages(buildstate);
		}

		LWLockRelease(flushLock);

		return HnswInsertTupleOnDisk(index, support, value, heaptid, true);
	}

	/* Ok, we can proceed to allocate the element */
	element = HnswInitElement(base, heaptid, buildstate->m, buildstate->ml, buildstate->maxLevel, allocator);
	valuePtr = HnswAlloc(allocator, valueSize);

	/*
	 * We have now allocated the space needed for the element, so we don't
	 * need the allocator lock anymore. Release it and initialize the rest of
	 * the element.
	 */
	LWLockRelease(&graph->allocatorLock);

	/* Copy the datum */
	memcpy(valuePtr, DatumGetPointer(value), valueSize);
	HnswPtrStore(base, element->value, valuePtr);

	/* Create a lock for the element */
	LWLockInitialize(&element->lock, hnsw_lock_tranche_id);

	/* Insert tuple */
	InsertTupleInMemory(buildstate, element);

	/* Release flush lock */
	LWLockRelease(flushLock);

	return true;
}

static bool
InsertTupleColumn(Relation index, Datum *values, bool *isnull,
				  ItemPointer heaptid, HnswBuildState *buildstate, int col,
				  int64 curRow)
{
	HnswGraph  *graph = buildstate->graph;
	HnswElement element;
	HnswAllocator *allocator = &buildstate->allocator;
	HnswSupport *support = &buildstate->support;
	Size		valueSize;
	Pointer		valuePtr;
	LWLock	   *flushLock = &graph->flushLock;
	char	   *base = buildstate->hnswarea;
	Datum		value;

	if (!HnswFormIndexValue(&value, values, isnull, buildstate->typeInfo, support))
		return false;

	valueSize = VARSIZE_ANY(DatumGetPointer(value));

	LWLockAcquire(flushLock, LW_SHARED);

	if (graph->flushed)
	{
		LWLockRelease(flushLock);
		if (HnswInsertTupleOnDiskMulti(index, support, value, heaptid, true, col))
		{
			SpinLockAcquire(&graph->lock);
			graph->diskInserts++;
			SpinLockRelease(&graph->lock);
			return true;
		}
		return false;
	}

	LWLockAcquire(&graph->allocatorLock, LW_EXCLUSIVE);

	if (graph->memoryUsed >= graph->memoryTotal)
	{
		LWLockRelease(&graph->allocatorLock);
		LWLockRelease(flushLock);
		LWLockAcquire(flushLock, LW_EXCLUSIVE);

		if (!graph->flushed)
		{
			int64		curTuples;

			SpinLockAcquire(&graph->lock);
			curTuples = (int64) graph->indtuples;
			SpinLockRelease(&graph->lock);

			ereport(NOTICE,
					(errmsg("hnsw graph no longer fits into maintenance_work_mem after " INT64_FORMAT " tuples",
							curTuples),
					 errdetail("Building will take significantly more time."),
					 errhint("Increase maintenance_work_mem to speed up builds.")));

			graph->flushAtRow = (curRow > 0) ? curRow : curTuples;
			graph->flushAtTuples = curTuples;
			FlushPagesColumn(buildstate, col);
		}

		LWLockRelease(flushLock);
		if (HnswInsertTupleOnDiskMulti(index, support, value, heaptid, true, col))
		{
			SpinLockAcquire(&graph->lock);
			graph->diskInserts++;
			SpinLockRelease(&graph->lock);
			return true;
		}
		return false;
	}

	element = HnswInitElement(base, heaptid, buildstate->m, buildstate->ml,
							 buildstate->maxLevel, allocator);
	valuePtr = HnswAlloc(allocator, valueSize);

	if (graph->memoryUsed > graph->peakMemory)
		graph->peakMemory = graph->memoryUsed;

	LWLockRelease(&graph->allocatorLock);

	memcpy(valuePtr, DatumGetPointer(value), valueSize);
	HnswPtrStore(base, element->value, valuePtr);

	LWLockInitialize(&element->lock, hnsw_lock_tranche_id);

	InsertTupleInMemory(buildstate, element);

	LWLockRelease(flushLock);

	return true;
}

typedef struct HnswBuildColumnState
{
	HnswBuildState *buildstate;
	int			col;
	double		progressBase;
	int64		rowsScanned;
} HnswBuildColumnState;

/*
 * Callback for table_index_build_scan
 */
static void
BuildCallback(Relation index, ItemPointer tid, Datum *values,
			  bool *isnull, bool tupleIsAlive, void *state)
{
	HnswBuildState *buildstate = (HnswBuildState *) state;
	HnswGraph  *graph = buildstate->graph;
	MemoryContext oldCtx;

	/* Skip nulls */
	if (isnull[0])
		return;

	/* Use memory context */
	oldCtx = MemoryContextSwitchTo(buildstate->tmpCtx);

	/* Insert tuple */
	if (InsertTuple(index, values, isnull, tid, buildstate))
	{
		/* Update progress */
		SpinLockAcquire(&graph->lock);
		pgstat_progress_update_param(PROGRESS_CREATEIDX_TUPLES_DONE, ++graph->indtuples);
		SpinLockRelease(&graph->lock);
	}

	/* Reset memory context */
	MemoryContextSwitchTo(oldCtx);
	MemoryContextReset(buildstate->tmpCtx);
}

static void
BuildCallbackColumn(Relation index, ItemPointer tid, Datum *values,
				   bool *isnull, bool tupleIsAlive, void *state)
{
	HnswBuildColumnState *columnstate = (HnswBuildColumnState *) state;
	HnswBuildState *buildstate = columnstate->buildstate;
	HnswGraph  *graph = buildstate->graph;
	MemoryContext oldCtx;
	Datum		vals1[1];
	bool		nulls1[1];

	columnstate->rowsScanned++;

	if (isnull[columnstate->col])
		return;

	oldCtx = MemoryContextSwitchTo(buildstate->tmpCtx);

	vals1[0] = values[columnstate->col];
	nulls1[0] = false;

	if (InsertTupleColumn(index, vals1, nulls1, tid, buildstate,
						  columnstate->col, columnstate->rowsScanned))
	{
		SpinLockAcquire(&graph->lock);
		graph->indtuples++;
		pgstat_progress_update_param(PROGRESS_CREATEIDX_TUPLES_DONE,
									  (int64) (columnstate->progressBase + graph->indtuples));
		SpinLockRelease(&graph->lock);
	}

	MemoryContextSwitchTo(oldCtx);
	MemoryContextReset(buildstate->tmpCtx);
}

/*
 * Collaborative build helpers (shared scan, unified budget, selective flush)
 */
static const char *
HydexBuildModeName(int mode)
{
	switch (mode)
	{
		case HYDEX_BUILD_COLUMN:
			return "column";
		case HYDEX_BUILD_SHARED_WHOLE:
			return "shared_whole";
		case HYDEX_BUILD_SHARED_SELECTIVE:
			return "shared_selective";
		default:
			return "unknown";
	}
}

static const char *
HydexBudgetModeName(int mode)
{
	switch (mode)
	{
		case HYDEX_BUDGET_FIXED:
			return "fixed";
		case HYDEX_BUDGET_SHARED:
			return "shared";
		default:
			return "unknown";
	}
}

static Size
ComputeAuxMemory(Size budgetTotal, int nworkers)
{
	Size		aux = (Size) 2 * 1024 * 1024 + (Size) nworkers * (Size) 256 * 1024;
	Size		maxAux = budgetTotal / 4;

	if (aux > maxAux)
		aux = maxAux;

	return aux;
}

static Size
ComputeSlabSize(Size netBudget)
{
	if (netBudget < (Size) 512 * 1024)
		return (Size) 64 * 1024;
	if (netBudget <= (Size) 256 * 1024 * 1024)
		return (Size) 256 * 1024;
	return (Size) 1024 * 1024;
}

static Size
EstElementAllocBytes(int m, int level, Size valueSize, bool serialContext)
{
	Size		overhead = serialContext ? 64 : 0;
	Size		total = 0;
	int			lc;

	total += MAXALIGN(sizeof(HnswElementData)) + overhead;
	total += MAXALIGN(sizeof(HnswNeighborArrayPtr) * (Size) (level + 1)) + overhead;
	for (lc = 0; lc <= level; lc++)
		total += MAXALIGN(HNSW_NEIGHBOR_ARRAY_SIZE(HnswGetLayerM(m, lc))) + overhead;
	total += MAXALIGN(valueSize) + overhead;

	return total;
}

static Size
SumLiveGraphMemory(HnswBuildStateMulti *mstate)
{
	Size		total = 0;
	int			c;

	for (c = 0; c < mstate->nkeys; c++)
	{
		HnswGraph  *g = mstate->cols[c].graph;

		if (!g->flushed)
			total += g->memoryUsed;
	}
	return total;
}

static void
UpdatePeakMemoryStats(HnswBuildStateMulti *mstate, int col)
{
	HnswGraph  *graph = mstate->cols[col].graph;
	HnswSharedMulti *shared = mstate->hnswshared;
	Size		auxMemory = (shared != NULL) ? shared->auxMemory : mstate->auxMemory;
	Size		liveTotal;

	if (graph->memoryUsed > graph->peakMemory)
		graph->peakMemory = graph->memoryUsed;

	liveTotal = auxMemory + SumLiveGraphMemory(mstate);
	if (shared != NULL)
	{
		if (liveTotal > shared->peakTotalMemory)
			shared->peakTotalMemory = liveTotal;
	}
	else
	{
		if (liveTotal > mstate->peakTotalMemory)
			mstate->peakTotalMemory = liveTotal;
	}
}

/*
 * Flush one column graph to disk under its exclusive flushLock and reclaim
 * its build memory (either DSM slabs or serial GenerationContext).
 */
static void
FlushColumnLocked(HnswBuildStateMulti *mstate, int col, bool midBuild)
{
	HnswBuildState *bs = &mstate->cols[col];
	HnswGraph  *graph = bs->graph;
	HnswSharedMulti *shared = mstate->hnswshared;

	LWLockAcquire(&graph->flushLock, LW_EXCLUSIVE);

	if (!graph->flushed)
	{
		int64		curRows = -1;
		int64		curTuples = -1;

		if (midBuild)
		{
			if (shared != NULL)
				curRows = (int64) pg_atomic_read_u64(&shared->rowsScanned);
			else
				curRows = mstate->rowsScanned;

			SpinLockAcquire(&graph->lock);
			curTuples = (int64) graph->indtuples;
			SpinLockRelease(&graph->lock);

			ereport(NOTICE,
					(errmsg("hydex graph col %d no longer fits into maintenance_work_mem after " INT64_FORMAT " tuples (row " INT64_FORMAT ")",
							col + 1, curTuples, curRows),
					 errdetail("Switching column %d to on-disk build.", col + 1)));
		}

		CreateGraphPagesColumn(bs, col);
		WriteNeighborTuples(bs);

		if (shared != NULL)
		{
			int32	   *slabNext = SlabNextFromHnswSharedMulti(shared);
			int32		s;

			LWLockAcquire(&shared->budgetLock, LW_EXCLUSIVE);

			s = graph->slabHead;
			while (s >= 0)
			{
				int32		next = slabNext[s];

				slabNext[s] = shared->freeSlabHead;
				shared->freeSlabHead = s;
				shared->freeSlabCount++;
				s = next;
			}
			graph->slabHead = -1;
			graph->curSlabOff = 0;
			graph->slabCount = 0;
			graph->memoryUsed = 0;
			HnswPtrStore(bs->hnswarea, graph->head, (HnswElement) NULL);
			HnswPtrStore(bs->hnswarea, graph->entryPoint, (HnswElement) NULL);

			if (midBuild)
			{
				graph->flushAtRow = curRows;
				graph->flushAtTuples = curTuples;
			}
			graph->flushed = true;

			LWLockRelease(&shared->budgetLock);
		}
		else
		{
			if (bs->graphCtx != NULL)
			{
				MemoryContextDelete(bs->graphCtx);
				bs->graphCtx = NULL;
			}
			graph->memoryUsed = 0;
			graph->chunkUsedEst = 0;
			HnswPtrStore(bs->hnswarea, graph->head, (HnswElement) NULL);
			HnswPtrStore(bs->hnswarea, graph->entryPoint, (HnswElement) NULL);

			if (midBuild)
			{
				graph->flushAtRow = curRows;
				graph->flushAtTuples = curTuples;
			}
			graph->flushed = true;
		}
	}

	LWLockRelease(&graph->flushLock);
}

/*
 * Algorithm 3.1: Insert a pre-formed column value under unified (or fixed)
 * budget with selective per-graph flush (or whole-graph flush for Variant C).
 *
 * Parallel fast path: if the element fits inside the graph's active slab under
 * the per-graph allocatorLock, deltaM == 0 and R == 0 unconditionally, avoiding
 * global budgetLock contention on ~99.7% of inserts.
 */
static bool
InsertTupleCollaborativeValue(HnswBuildStateMulti *mstate, int col,
							  Datum value, ItemPointer heaptid)
{
	HnswBuildState *bs = &mstate->cols[col];
	HnswGraph  *graph = bs->graph;
	HnswSupport *support = &bs->support;
	HnswSharedMulti *shared = mstate->hnswshared;
	char	   *base = bs->hnswarea;
	Size		valueSize;
	int			level;
	Size		elemBytes;
	bool		isParallel = (shared != NULL);
	Size		slabSize = isParallel ? shared->slabSize : mstate->slabSize;
	Size		auxMemory = isParallel ? shared->auxMemory : mstate->auxMemory;
	Size		netBudget;
	Size		budgetEff;

	valueSize = VARSIZE_ANY(DatumGetPointer(value));
	level = HnswComputeElementLevel(bs->ml, bs->maxLevel);
	elemBytes = EstElementAllocBytes(bs->m, level, valueSize, !isParallel);

	if (isParallel)
	{
		netBudget = (Size) shared->numSlabs * slabSize;
		budgetEff = auxMemory + netBudget;
	}
	else
	{
		netBudget = (mstate->budgetTotal > auxMemory) ? (mstate->budgetTotal - auxMemory) : 0;
		budgetEff = mstate->budgetTotal;
	}

	/* While state[g] == MEM */
	for (;;)
	{
		Size		deltaM;
		Size		gap = 0;
		bool		needNewSlab;
		int			victim = -1;
		bool		flushAll = false;

		LWLockAcquire(&graph->flushLock, LW_SHARED);

		if (graph->flushed)
		{
			LWLockRelease(&graph->flushLock);
			break;
		}

		if (isParallel)
		{
			LWLockAcquire(&graph->allocatorLock, LW_EXCLUSIVE);

			/* Fast path (~99.7%): fits in active slab -> deltaM == 0, R == 0 */
			if (graph->slabHead >= 0 && graph->curSlabOff + elemBytes <= slabSize)
			{
				HnswElement element;
				Pointer		valuePtr;

				element = HnswInitElementWithLevel(base, heaptid, bs->m, level, &bs->allocator);
				valuePtr = HnswAlloc(&bs->allocator, valueSize);

				LWLockRelease(&graph->allocatorLock);

				memcpy(valuePtr, DatumGetPointer(value), valueSize);
				HnswPtrStore(base, element->value, valuePtr);
				LWLockInitialize(&element->lock, hnsw_lock_tranche_id);

				InsertTupleInMemory(bs, element);

				LWLockRelease(&graph->flushLock);
				return true;
			}

			/* Slow path (~0.3%): need a new slab -> coordinate under budgetLock */
			LWLockAcquire(&shared->budgetLock, LW_EXCLUSIVE);
		}

		/* Estimate conservative Delta M (Algorithm 3.1 line 1) */
		if (isParallel)
			needNewSlab = (graph->slabHead < 0 ||
						   graph->curSlabOff + elemBytes > slabSize);
		else
			needNewSlab = (bs->graphCtx == NULL ||
						   graph->chunkUsedEst + elemBytes + 256 > slabSize);

		deltaM = needNewSlab ? slabSize : 0;

		/* Compute budget gap R (Eq 3.2 - 3.3, or fixed per-column ablation) */
		if (mstate->budgetMode == HYDEX_BUDGET_FIXED)
		{
			Size		capCol;

			if (isParallel)
				capCol = (Size) graph->maxSlabs * slabSize;
			else
				capCol = netBudget / (Size) mstate->nkeys;

			if (graph->memoryUsed + deltaM > capCol)
				gap = graph->memoryUsed + deltaM - capCol;
		}
		else
		{
			Size		liveMem = auxMemory + SumLiveGraphMemory(mstate);

			if (liveMem + deltaM > budgetEff)
				gap = liveMem + deltaM - budgetEff;
		}

		if (gap == 0)
		{
			HnswElement element;
			Pointer		valuePtr;
			Size		oldMem = graph->memoryUsed;

			if (!isParallel && bs->graphCtx == NULL)
			{
				bs->graphCtx = GenerationContextCreate(mstate->graphParentCtx,
													   "Hnsw build graph context",
#if PG_VERSION_NUM >= 150000
													   0, slabSize,
#endif
													   slabSize);
				graph->memoryUsed = MemoryContextMemAllocated(bs->graphCtx, false);
				graph->chunkUsedEst = 0;
				oldMem = graph->memoryUsed;
			}

			element = HnswInitElementWithLevel(base, heaptid, bs->m, level, &bs->allocator);
			valuePtr = HnswAlloc(&bs->allocator, valueSize);

			if (!isParallel)
			{
				Size		newMem = MemoryContextMemAllocated(bs->graphCtx, false);

				if (newMem > oldMem)
					graph->chunkUsedEst = elemBytes;
				else
					graph->chunkUsedEst += elemBytes;
				graph->memoryUsed = newMem;
			}

			UpdatePeakMemoryStats(mstate, col);

			if (isParallel)
			{
				LWLockRelease(&shared->budgetLock);
				LWLockRelease(&graph->allocatorLock);
			}

			memcpy(valuePtr, DatumGetPointer(value), valueSize);
			HnswPtrStore(base, element->value, valuePtr);
			LWLockInitialize(&element->lock, hnsw_lock_tranche_id);

			InsertTupleInMemory(bs, element);

			LWLockRelease(&graph->flushLock);
			return true;
		}

		/* gap > 0: select graph(s) to flush */
		if (mstate->buildMode == HYDEX_BUILD_SHARED_WHOLE)
		{
			flushAll = true;
		}
		else if (mstate->budgetMode == HYDEX_BUDGET_FIXED)
		{
			victim = col;
		}
		else
		{
			/* Algorithm 3.1 lines 8-13: pick argmax M_{h,free}, tie-break by col */
			Size		bestFree = 0;
			int			bestCol = -1;
			int			c;

			for (c = 0; c < mstate->nkeys; c++)
			{
				HnswGraph  *cg = mstate->cols[c].graph;

				if (!cg->flushed && cg->memoryUsed > bestFree)
				{
					bestFree = cg->memoryUsed;
					bestCol = c;
				}
			}

			if (deltaM > netBudget || bestCol < 0)
				victim = col;
			else
				victim = bestCol;
		}

		if (isParallel)
		{
			LWLockRelease(&shared->budgetLock);
			LWLockRelease(&graph->allocatorLock);
		}

		/* Always release shared flushLock before acquiring any exclusive flushLock */
		LWLockRelease(&graph->flushLock);

		if (flushAll)
		{
			int			c;

			for (c = 0; c < mstate->nkeys; c++)
				FlushColumnLocked(mstate, c, true);
		}
		else
		{
			FlushColumnLocked(mstate, victim, true);
		}
	}

	/* Algorithm 3.1 line 19: state[g] == DISK -> on-disk insert */
	if (HnswInsertTupleOnDiskMulti(mstate->index, support, value, heaptid, true, col))
	{
		SpinLockAcquire(&graph->lock);
		graph->diskInserts++;
		SpinLockRelease(&graph->lock);
		return true;
	}

	return false;
}

/*
 * Drain buffered micro-batch column-by-column to preserve L2/L3 cache & TLB
 * locality across both graphs while maintaining single shared heap scan.
 */
static void
FlushCollaborativeBatch(HnswBuildStateMulti *mstate)
{
	HnswSharedMulti *shared = mstate->hnswshared;
	MemoryContext oldCtx;
	int			n = mstate->batchCount;
	int			col;

	if (n <= 0)
		return;

	if (shared != NULL)
		pg_atomic_fetch_add_u64(&shared->rowsScanned, (uint64) n);
	else
		mstate->rowsScanned += n;

	oldCtx = MemoryContextSwitchTo(mstate->callbackTmpCtx);

	for (col = 0; col < mstate->nkeys; col++)
	{
		int			i;
		int64		inserted = 0;

		for (i = 0; i < n; i++)
		{
			HydexBatchRow *row = &mstate->batchRows[i];

			if (!row->valid[col])
				continue;

			if (InsertTupleCollaborativeValue(mstate, col, row->vals[col], &row->tid))
				inserted++;

			MemoryContextReset(mstate->callbackTmpCtx);
		}

		if (inserted > 0)
		{
			HnswGraph  *graph = mstate->cols[col].graph;
			double		totalTuples = 0;
			int			c;

			SpinLockAcquire(&graph->lock);
			graph->indtuples += (double) inserted;
			SpinLockRelease(&graph->lock);

			for (c = 0; c < mstate->nkeys; c++)
				totalTuples += mstate->cols[c].graph->indtuples;

			pgstat_progress_update_param(PROGRESS_CREATEIDX_TUPLES_DONE,
										 (int64) totalTuples);
		}
	}

	MemoryContextSwitchTo(oldCtx);
	MemoryContextReset(mstate->batchCtx);
	mstate->batchCount = 0;
}

/*
 * Shared heap scan callback: extract and buffer each row's non-null vector keys
 * into a small per-worker micro-batch, then dispatch column-by-column.
 */
static void
BuildCallbackMulti(Relation index, ItemPointer tid, Datum *values,
				   bool *isnull, bool tupleIsAlive, void *state)
{
	HnswBuildStateMulti *mstate = (HnswBuildStateMulti *) state;
	HydexBatchRow *row = &mstate->batchRows[mstate->batchCount];
	MemoryContext oldCtx;
	int			col;

	oldCtx = MemoryContextSwitchTo(mstate->batchCtx);

	row->tid = *tid;
	for (col = 0; col < mstate->nkeys; col++)
	{
		HnswBuildState *bs = &mstate->cols[col];
		Datum		vals1[1];
		bool		nulls1[1];
		Datum		formed;

		if (isnull[col])
		{
			row->valid[col] = false;
			continue;
		}

		vals1[0] = values[col];
		nulls1[0] = false;

		if (HnswFormIndexValue(&formed, vals1, nulls1, bs->typeInfo, &bs->support))
		{
			row->vals[col] = datumCopy(formed, false, -1);
			row->valid[col] = true;
		}
		else
		{
			row->valid[col] = false;
		}
	}

	MemoryContextSwitchTo(oldCtx);

	mstate->batchCount++;
	if (mstate->batchCount >= HYDEX_SCAN_BATCH_SIZE)
		FlushCollaborativeBatch(mstate);
}


/*
 * Initialize the graph
 */
// todo dkx
static void
InitGraph(HnswGraph * graph, char *base, Size memoryTotal)
{
	/* Initialize the lock tranche if needed */
	HnswInitLockTranche();

	HnswPtrStore(base, graph->head, (HnswElement) NULL);
	HnswPtrStore(base, graph->entryPoint, (HnswElement) NULL);
	graph->memoryUsed = 0;
	graph->memoryTotal = memoryTotal;
	graph->slabHead = -1;
	graph->curSlabOff = 0;
	graph->slabCount = 0;
	graph->maxSlabs = 0;
	graph->chunkUsedEst = 0;
	graph->peakMemory = 0;
	graph->flushAtRow = -1;
	graph->flushAtTuples = -1;
	graph->diskInserts = 0;
	graph->flushed = false;
	graph->indtuples = 0;
	SpinLockInit(&graph->lock);
	LWLockInitialize(&graph->entryLock, hnsw_lock_tranche_id);
	LWLockInitialize(&graph->entryWaitLock, hnsw_lock_tranche_id);
	LWLockInitialize(&graph->allocatorLock, hnsw_lock_tranche_id);
	LWLockInitialize(&graph->flushLock, hnsw_lock_tranche_id);
}

/*
 * Initialize an allocator
 */
static void
InitAllocator(HnswAllocator * allocator, void *(*alloc) (Size size, void *state), void *state)
{
	allocator->alloc = alloc;
	allocator->state = state;
}

/*
 * Memory context allocator
 */
static void *
HnswMemoryContextAlloc(Size size, void *state)
{
	HnswBuildState *buildstate = (HnswBuildState *) state;
	void	   *chunk = MemoryContextAlloc(buildstate->graphCtx, size);

	buildstate->graph->memoryUsed = MemoryContextMemAllocated(buildstate->graphCtx, false);

	return chunk;
}

/*
 * Shared memory allocator
 */
static void *
HnswSharedMemoryAlloc(Size size, void *state)
{
	HnswBuildState *buildstate = (HnswBuildState *) state;
	void	   *chunk = buildstate->hnswarea + buildstate->graph->memoryUsed;

	buildstate->graph->memoryUsed += MAXALIGN(size);
	return chunk;
}

/*
 * Unified opposite-end DSM slab-pool allocator for parallel collaborative build.
 * Col 0 allocates upward from slab 0; col 1 allocates downward from numSlabs-1
 * so both graphs stay virtually contiguous until a selective flush recycles slabs.
 */
static void *
HnswSharedSlabAlloc(Size size, void *state)
{
	HnswBuildState *buildstate = (HnswBuildState *) state;
	HnswSharedMulti *shared = buildstate->hnswsharedmulti;
	HnswGraph  *graph = buildstate->graph;
	int32	   *slabNext = SlabNextFromHnswSharedMulti(shared);
	Size		aligned = MAXALIGN(size);
	char	   *chunk;

	if (aligned > shared->slabSize)
		elog(ERROR, "hydex allocation size %zu exceeds slab size %zu",
			 aligned, shared->slabSize);

	if (graph->slabHead < 0 || graph->curSlabOff + aligned > shared->slabSize)
	{
		int32		s;

		if (shared->lowSlabCursor <= shared->highSlabCursor)
		{
			if (buildstate->col == 0)
				s = shared->lowSlabCursor++;
			else
				s = shared->highSlabCursor--;
		}
		else
		{
			s = shared->freeSlabHead;
			if (s < 0)
				elog(ERROR, "hydex shared slab pool exhausted unexpectedly");
			shared->freeSlabHead = slabNext[s];
		}

		shared->freeSlabCount--;
		slabNext[s] = graph->slabHead;
		graph->slabHead = s;
		graph->curSlabOff = (s == 0 ? MAXALIGN(1) : 0);
		graph->slabCount++;
		graph->memoryUsed = (Size) graph->slabCount * shared->slabSize;
	}

	chunk = buildstate->hnswarea + (Size) graph->slabHead * shared->slabSize + graph->curSlabOff;
	graph->curSlabOff += aligned;
	return chunk;
}

/*
 * Initialize the build state
 */
static void
InitBuildState(HnswBuildState * buildstate, Relation heap, Relation index, IndexInfo *indexInfo, ForkNumber forkNum)
{
	buildstate->heap = heap;
	buildstate->index = index;
	buildstate->indexInfo = indexInfo;
	buildstate->forkNum = forkNum;
	buildstate->typeInfo = HnswGetTypeInfo(index);

	buildstate->m = HnswGetM(index);
	buildstate->efConstruction = HnswGetEfConstruction(index);
	buildstate->dimensions = TupleDescAttr(index->rd_att, 0)->atttypmod;

	/* Disallow varbit since require fixed dimensions */
	if (TupleDescAttr(index->rd_att, 0)->atttypid == VARBITOID)
		ereport(ERROR,
				(errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
				 errmsg("type not supported for hnsw index")));

	/* Require column to have dimensions to be indexed */
	if (buildstate->dimensions < 0)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("column does not have dimensions")));

	if (buildstate->dimensions > buildstate->typeInfo->maxDimensions)
		ereport(ERROR,
				(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				 errmsg("column cannot have more than %d dimensions for hnsw index", buildstate->typeInfo->maxDimensions)));

	if (buildstate->efConstruction < 2 * buildstate->m)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("ef_construction must be greater than or equal to 2 * m")));

	buildstate->reltuples = 0;
	buildstate->indtuples = 0;

	/* Get support functions */
	HnswInitSupport(&buildstate->support, index);

	InitGraph(&buildstate->graphData, NULL, (Size) maintenance_work_mem * 1024L);
	buildstate->graph = &buildstate->graphData;
	buildstate->ml = HnswGetMl(buildstate->m);
	buildstate->maxLevel = HnswGetMaxLevel(buildstate->m);

	buildstate->graphCtx = GenerationContextCreate(CurrentMemoryContext,
												   "Hnsw build graph context",
#if PG_VERSION_NUM >= 150000
												   1024 * 1024, 1024 * 1024,
#endif
												   1024 * 1024);
	buildstate->tmpCtx = AllocSetContextCreate(CurrentMemoryContext,
											   "Hnsw build temporary context",
											   ALLOCSET_DEFAULT_SIZES);

	InitAllocator(&buildstate->allocator, &HnswMemoryContextAlloc, buildstate);

	buildstate->hnswleader = NULL;
	buildstate->hnswshared = NULL;
	buildstate->hnswarea = NULL;
}


static void
InitBuildStateColumnInternal(HnswBuildState *buildstate, Relation heap, Relation index,
							 IndexInfo *indexInfo, ForkNumber forkNum, int col,
							 bool createGraphCtx, bool createTmpCtx)
{
	MemSet(buildstate, 0, sizeof(HnswBuildState));

	if (col < 0 || col >= indexInfo->ii_NumIndexKeyAttrs)
		elog(ERROR, "hnsw build column out of range: col=%d nkeys=%d",
			 col, indexInfo->ii_NumIndexKeyAttrs);

	buildstate->heap = heap;
	buildstate->index = index;
	buildstate->indexInfo = indexInfo;
	buildstate->forkNum = forkNum;
	buildstate->typeInfo = HnswGetTypeInfoColumn(index, col);

	buildstate->m = HnswGetMColumn(index, col);
	buildstate->efConstruction = HnswGetEfConstructionColumn(index, col);
	buildstate->dimensions = TupleDescAttr(index->rd_att, col)->atttypmod;

	if (TupleDescAttr(index->rd_att, col)->atttypid == VARBITOID)
		ereport(ERROR,
				(errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
				 errmsg("type not supported for hnsw index")));

	if (buildstate->dimensions < 0)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("column does not have dimensions")));

	if (buildstate->dimensions > buildstate->typeInfo->maxDimensions)
		ereport(ERROR,
				(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				 errmsg("column cannot have more than %d dimensions for hnsw index",
						buildstate->typeInfo->maxDimensions)));

	if (buildstate->efConstruction < 2 * buildstate->m)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("ef_construction must be greater than or equal to 2 * m")));

	buildstate->reltuples = 0;
	buildstate->indtuples = 0;

	HnswInitSupportColumn(&buildstate->support, index, col);

	InitGraph(&buildstate->graphData, NULL, (Size) maintenance_work_mem * 1024L);
	buildstate->graph = &buildstate->graphData;
	buildstate->ml = HnswGetMl(buildstate->m);
	buildstate->maxLevel = HnswGetMaxLevel(buildstate->m);

	if (createGraphCtx)
		buildstate->graphCtx = GenerationContextCreate(CurrentMemoryContext,
													   "Hnsw build graph context",
#if PG_VERSION_NUM >= 150000
													   1024 * 1024, 1024 * 1024,
#endif
													   1024 * 1024);
	else
		buildstate->graphCtx = NULL;

	if (createTmpCtx)
		buildstate->tmpCtx = AllocSetContextCreate(CurrentMemoryContext,
												   "Hnsw build temporary context",
												   ALLOCSET_DEFAULT_SIZES);
	else
		buildstate->tmpCtx = NULL;

	InitAllocator(&buildstate->allocator, &HnswMemoryContextAlloc, buildstate);

	buildstate->col = col;
	buildstate->hnswleader = NULL;
	buildstate->hnswshared = NULL;
	buildstate->hnswsharedmulti = NULL;
	buildstate->hnswarea = NULL;
}

static void
InitBuildStateColumn(HnswBuildState *buildstate, Relation heap, Relation index,
					 IndexInfo *indexInfo, ForkNumber forkNum, int col)
{
	InitBuildStateColumnInternal(buildstate, heap, index, indexInfo, forkNum,
								 col, true, true);
}

static void
InitBuildStateMulti(HnswBuildStateMulti *buildstatemulti,
					Relation heap, Relation index, IndexInfo *indexInfo, ForkNumber forkNum)
{
	int			nkeys = indexInfo->ii_NumIndexKeyAttrs;
	Size		netBudget;
	bool		isColumnMode;
	int			col;

	MemSet(buildstatemulti, 0, sizeof(HnswBuildStateMulti));

	buildstatemulti->heap = heap;
	buildstatemulti->index = index;
	buildstatemulti->indexInfo = indexInfo;
	buildstatemulti->forkNum = forkNum;
	buildstatemulti->nkeys = nkeys;

	buildstatemulti->buildMode = hydex_build_mode;
	buildstatemulti->budgetMode = hydex_memory_budget_mode;
	buildstatemulti->budgetTotal = (Size) maintenance_work_mem * 1024L;
	buildstatemulti->auxMemory = ComputeAuxMemory(buildstatemulti->budgetTotal, 0);
	netBudget = (buildstatemulti->budgetTotal > buildstatemulti->auxMemory) ?
		(buildstatemulti->budgetTotal - buildstatemulti->auxMemory) : 0;
	buildstatemulti->slabSize = ComputeSlabSize(netBudget);
	buildstatemulti->peakTotalMemory = buildstatemulti->auxMemory;
	buildstatemulti->rowsScanned = 0;
	buildstatemulti->heapScans = 0;
	buildstatemulti->workersLaunched = 0;

	buildstatemulti->graphParentCtx = CurrentMemoryContext;
	isColumnMode = (buildstatemulti->buildMode == HYDEX_BUILD_COLUMN);

	if (!isColumnMode)
	{
		buildstatemulti->callbackTmpCtx = AllocSetContextCreate(CurrentMemoryContext,
																"Hydex collaborative build tmp context",
																ALLOCSET_DEFAULT_SIZES);
		buildstatemulti->batchCtx = AllocSetContextCreate(CurrentMemoryContext,
														  "Hydex collaborative build batch context",
														  ALLOCSET_DEFAULT_SIZES);
		buildstatemulti->batchRows = (HydexBatchRow *) palloc0(sizeof(HydexBatchRow) * HYDEX_SCAN_BATCH_SIZE);
		buildstatemulti->batchCount = 0;
	}
	else
	{
		buildstatemulti->callbackTmpCtx = NULL;
		buildstatemulti->batchCtx = NULL;
		buildstatemulti->batchRows = NULL;
		buildstatemulti->batchCount = 0;
	}

	buildstatemulti->cols = (HnswBuildState *) palloc0(sizeof(HnswBuildState) * nkeys);

	for (col = 0; col < nkeys; col++)
		InitBuildStateColumnInternal(&buildstatemulti->cols[col], heap, index, indexInfo,
									 forkNum, col, isColumnMode, isColumnMode);
}

/*
 * Free resources
 */
static void
FreeBuildState(HnswBuildState * buildstate)
{
	if (buildstate->graphCtx != NULL)
	{
		MemoryContextDelete(buildstate->graphCtx);
		buildstate->graphCtx = NULL;
	}
	if (buildstate->tmpCtx != NULL)
	{
		MemoryContextDelete(buildstate->tmpCtx);
		buildstate->tmpCtx = NULL;
	}
}

/*
 * Within leader, wait for end of heap scan
 */
static double
ParallelHeapScan(HnswBuildState * buildstate)
{
	HnswShared *hnswshared = buildstate->hnswleader->hnswshared;
	int			nparticipanttuplesorts;
	double		reltuples;

	nparticipanttuplesorts = buildstate->hnswleader->nparticipanttuplesorts;
	for (;;)
	{
		SpinLockAcquire(&hnswshared->mutex);
		if (hnswshared->nparticipantsdone == nparticipanttuplesorts)
		{
			buildstate->graph = &hnswshared->graphData;
			buildstate->hnswarea = buildstate->hnswleader->hnswarea;
			reltuples = hnswshared->reltuples;
			SpinLockRelease(&hnswshared->mutex);
			break;
		}
		SpinLockRelease(&hnswshared->mutex);

		ConditionVariableSleep(&hnswshared->workersdonecv,
							   WAIT_EVENT_PARALLEL_CREATE_INDEX_SCAN);
	}

	ConditionVariableCancelSleep();

	return reltuples;
}

/*
 * Perform a worker's portion of a parallel insert
 */
static void
HnswParallelScanAndInsert(Relation heapRel, Relation indexRel, HnswShared * hnswshared, char *hnswarea, bool progress)
{
	HnswBuildState buildstate;
	TableScanDesc scan;
	double		reltuples;
	IndexInfo  *indexInfo;

	/* Join parallel scan */
	indexInfo = BuildIndexInfo(indexRel);
	indexInfo->ii_Concurrent = hnswshared->isconcurrent;
	if (hnswshared->multiBuild)
		InitBuildStateColumn(&buildstate, heapRel, indexRel, indexInfo,
							 MAIN_FORKNUM, hnswshared->buildCol);
	else
		InitBuildState(&buildstate, heapRel, indexRel, indexInfo, MAIN_FORKNUM);
	buildstate.graph = &hnswshared->graphData;
	buildstate.hnswarea = hnswarea;
	InitAllocator(&buildstate.allocator, &HnswSharedMemoryAlloc, &buildstate);
	scan = table_beginscan_parallel(heapRel,
									ParallelTableScanFromHnswShared(hnswshared));
	if (hnswshared->multiBuild)
	{
		HnswBuildColumnState columnstate;

		columnstate.buildstate = &buildstate;
		columnstate.col = hnswshared->buildCol;
		columnstate.progressBase = hnswshared->progressBase;
		columnstate.rowsScanned = 0;

		reltuples = table_index_build_scan(heapRel, indexRel, indexInfo,
										   true, progress, BuildCallbackColumn,
										   (void *) &columnstate, scan);
	}
	else
		reltuples = table_index_build_scan(heapRel, indexRel, indexInfo,
										   true, progress, BuildCallback,
										   (void *) &buildstate, scan);

	/* Record statistics */
	SpinLockAcquire(&hnswshared->mutex);
	hnswshared->nparticipantsdone++;
	hnswshared->reltuples += reltuples;
	SpinLockRelease(&hnswshared->mutex);

	/* Log statistics */
	if (progress)
		ereport(DEBUG1, (errmsg("leader processed " INT64_FORMAT " tuples", (int64) reltuples)));
	else
		ereport(DEBUG1, (errmsg("worker processed " INT64_FORMAT " tuples", (int64) reltuples)));

	/* Notify leader */
	ConditionVariableSignal(&hnswshared->workersdonecv);

	FreeBuildState(&buildstate);
}

/*
 * Within leader, wait for end of collaborative parallel heap scan
 */
static double
ParallelHeapScanMulti(HnswBuildStateMulti *mstate)
{
	HnswSharedMulti *shared = mstate->hnswleader->hnswshared;
	int			nparticipants = mstate->hnswleader->nparticipants;
	double		reltuples;

	for (;;)
	{
		SpinLockAcquire(&shared->mutex);
		if (shared->nparticipantsdone == nparticipants)
		{
			reltuples = shared->reltuples;
			SpinLockRelease(&shared->mutex);
			break;
		}
		SpinLockRelease(&shared->mutex);

		ConditionVariableSleep(&shared->workersdonecv,
							   WAIT_EVENT_PARALLEL_CREATE_INDEX_SCAN);
	}

	ConditionVariableCancelSleep();

	return reltuples;
}

/*
 * Perform one participant's portion of a parallel collaborative multi-column build
 */
static void
HnswParallelMultiScanAndInsert(Relation heapRel, Relation indexRel,
							   HnswSharedMulti *shared, char *hnswarea, bool progress)
{
	HnswBuildStateMulti localstate;
	IndexInfo  *indexInfo;
	TableScanDesc scan;
	double		reltuples;
	int			col;

	MemSet(&localstate, 0, sizeof(HnswBuildStateMulti));

	indexInfo = BuildIndexInfo(indexRel);
	indexInfo->ii_Concurrent = shared->isconcurrent;

	localstate.heap = heapRel;
	localstate.index = indexRel;
	localstate.indexInfo = indexInfo;
	localstate.forkNum = MAIN_FORKNUM;
	localstate.nkeys = shared->nkeys;
	localstate.buildMode = shared->buildMode;
	localstate.budgetMode = shared->budgetMode;
	localstate.budgetTotal = shared->budgetTotal;
	localstate.auxMemory = shared->auxMemory;
	localstate.slabSize = shared->slabSize;
	localstate.graphParentCtx = CurrentMemoryContext;
	localstate.callbackTmpCtx = AllocSetContextCreate(CurrentMemoryContext,
													  "Hydex parallel collaborative tmp context",
													  ALLOCSET_DEFAULT_SIZES);
	localstate.batchCtx = AllocSetContextCreate(CurrentMemoryContext,
												"Hydex parallel collaborative batch context",
												ALLOCSET_DEFAULT_SIZES);
	localstate.batchRows = (HydexBatchRow *) palloc0(sizeof(HydexBatchRow) * HYDEX_SCAN_BATCH_SIZE);
	localstate.batchCount = 0;
	localstate.hnswshared = shared;
	localstate.hnswarea = hnswarea;
	localstate.cols = (HnswBuildState *) palloc0(sizeof(HnswBuildState) * shared->nkeys);

	for (col = 0; col < shared->nkeys; col++)
	{
		HnswBuildState *bs = &localstate.cols[col];

		InitBuildStateColumnInternal(bs, heapRel, indexRel, indexInfo,
									 MAIN_FORKNUM, col, false, false);
		bs->graph = HnswSharedMultiGetGraph(shared, col);
		bs->hnswarea = hnswarea;
		bs->hnswsharedmulti = shared;
		InitAllocator(&bs->allocator, &HnswSharedSlabAlloc, bs);
	}

	scan = table_beginscan_parallel(heapRel,
									ParallelTableScanFromHnswSharedMulti(shared));
	reltuples = table_index_build_scan(heapRel, indexRel, indexInfo,
									   true, progress, BuildCallbackMulti,
									   (void *) &localstate, scan);
	FlushCollaborativeBatch(&localstate);

	SpinLockAcquire(&shared->mutex);
	shared->nparticipantsdone++;
	shared->reltuples += reltuples;
	SpinLockRelease(&shared->mutex);

	if (progress)
		ereport(DEBUG1, (errmsg("leader processed " INT64_FORMAT " tuples (collaborative)", (int64) reltuples)));
	else
		ereport(DEBUG1, (errmsg("worker processed " INT64_FORMAT " tuples (collaborative)", (int64) reltuples)));

	ConditionVariableSignal(&shared->workersdonecv);

	for (col = 0; col < shared->nkeys; col++)
		FreeBuildState(&localstate.cols[col]);
	pfree(localstate.cols);
	pfree(localstate.batchRows);
	MemoryContextDelete(localstate.batchCtx);
	MemoryContextDelete(localstate.callbackTmpCtx);
}

/*
 * Perform work within a launched parallel process
 */
void
HnswParallelBuildMain(dsm_segment *seg, shm_toc *toc)
{
	char	   *sharedquery;
	HnswSharedMulti *sharedmulti;
	HnswShared *hnswshared;
	char	   *hnswarea;
	Relation	heapRel;
	Relation	indexRel;
	LOCKMODE	heapLockmode;
	LOCKMODE	indexLockmode;

	/* Set debug_query_string for individual workers first */
	sharedquery = shm_toc_lookup(toc, PARALLEL_KEY_QUERY_TEXT, true);
	debug_query_string = sharedquery;

	/* Report the query string from leader */
	pgstat_report_activity(STATE_RUNNING, debug_query_string);

	/* Check whether this is a collaborative multi-column parallel build */
	sharedmulti = shm_toc_lookup(toc, PARALLEL_KEY_HNSW_SHARED_MULTI, true);
	if (sharedmulti != NULL)
	{
		if (!sharedmulti->isconcurrent)
		{
			heapLockmode = ShareLock;
			indexLockmode = AccessExclusiveLock;
		}
		else
		{
			heapLockmode = ShareUpdateExclusiveLock;
			indexLockmode = RowExclusiveLock;
		}

		heapRel = table_open(sharedmulti->heaprelid, heapLockmode);
		indexRel = index_open(sharedmulti->indexrelid, indexLockmode);
		hnswarea = shm_toc_lookup(toc, PARALLEL_KEY_HNSW_AREA, false);

		HnswParallelMultiScanAndInsert(heapRel, indexRel, sharedmulti, hnswarea, false);

		index_close(indexRel, indexLockmode);
		table_close(heapRel, heapLockmode);
		return;
	}

	/* Legacy single-column / per-column Variant B parallel build */
	hnswshared = shm_toc_lookup(toc, PARALLEL_KEY_HNSW_SHARED, false);

	/* Open relations using lock modes known to be obtained by index.c */
	if (!hnswshared->isconcurrent)
	{
		heapLockmode = ShareLock;
		indexLockmode = AccessExclusiveLock;
	}
	else
	{
		heapLockmode = ShareUpdateExclusiveLock;
		indexLockmode = RowExclusiveLock;
	}

	/* Open relations within worker */
	heapRel = table_open(hnswshared->heaprelid, heapLockmode);
	indexRel = index_open(hnswshared->indexrelid, indexLockmode);

	hnswarea = shm_toc_lookup(toc, PARALLEL_KEY_HNSW_AREA, false);

	/* Perform inserts */
	HnswParallelScanAndInsert(heapRel, indexRel, hnswshared, hnswarea, false);

	/* Close relations within worker */
	index_close(indexRel, indexLockmode);
	table_close(heapRel, heapLockmode);
}

/*
 * End parallel build
 */
static void
HnswEndParallel(HnswLeader * hnswleader)
{
	/* Shutdown worker processes */
	WaitForParallelWorkersToFinish(hnswleader->pcxt);

	/* Free last reference to MVCC snapshot, if one was used */
	if (IsMVCCSnapshot(hnswleader->snapshot))
		UnregisterSnapshot(hnswleader->snapshot);
	DestroyParallelContext(hnswleader->pcxt);
	ExitParallelMode();
}

static void
HnswEndParallelMulti(HnswLeaderMulti *hnswleader)
{
	WaitForParallelWorkersToFinish(hnswleader->pcxt);

	if (IsMVCCSnapshot(hnswleader->snapshot))
		UnregisterSnapshot(hnswleader->snapshot);
	DestroyParallelContext(hnswleader->pcxt);
	ExitParallelMode();
}

/*
 * Return size of shared memory required for parallel index build
 */
static Size
ParallelEstimateShared(Relation heap, Snapshot snapshot)
{
	return add_size(BUFFERALIGN(sizeof(HnswShared)), table_parallelscan_estimate(heap, snapshot));
}

static Size
ParallelEstimateSharedMulti(Relation heap, Snapshot snapshot, int32 numSlabs)
{
	Size		sz = BUFFERALIGN(sizeof(HnswSharedMulti));

	sz = add_size(sz, BUFFERALIGN(sizeof(int32) * (Size) numSlabs));
	sz = add_size(sz, table_parallelscan_estimate(heap, snapshot));
	return sz;
}

/*
 * Within leader, participate as a parallel worker
 */
static void
HnswLeaderParticipateAsWorker(HnswBuildState * buildstate)
{
	HnswLeader *hnswleader = buildstate->hnswleader;

	/* Perform work common to all participants */
	HnswParallelScanAndInsert(buildstate->heap, buildstate->index, hnswleader->hnswshared, hnswleader->hnswarea, true);
}

/*
 * Begin parallel build
 */
static void
HnswBeginParallelInternal(HnswBuildState * buildstate, bool isconcurrent, int request,
						  bool multiBuild, int buildCol, double progressBase)
{
	ParallelContext *pcxt;
	Snapshot	snapshot;
	Size		esthnswshared;
	Size		esthnswarea;
	Size		estother;
	HnswShared *hnswshared;
	char	   *hnswarea;
	HnswLeader *hnswleader = (HnswLeader *) palloc0(sizeof(HnswLeader));
	bool		leaderparticipates = true;
	int			querylen;

#ifdef DISABLE_LEADER_PARTICIPATION
	leaderparticipates = false;
#endif

	/* Enter parallel mode and create context */
	EnterParallelMode();
	Assert(request > 0);
	pcxt = CreateParallelContext("hybrid_vector", "HnswParallelBuildMain", request);

	/* Get snapshot for table scan */
	if (!isconcurrent)
		snapshot = SnapshotAny;
	else
		snapshot = RegisterSnapshot(GetTransactionSnapshot());

	/* Estimate size of workspaces */
	esthnswshared = ParallelEstimateShared(buildstate->heap, snapshot);
	shm_toc_estimate_chunk(&pcxt->estimator, esthnswshared);

	/* Leave space for other objects in shared memory */
	/* Docker has a default limit of 64 MB for shm_size */
	/* which happens to be the default value of maintenance_work_mem */
	esthnswarea = maintenance_work_mem * 1024L;
	estother = 3 * 1024 * 1024;
	if (esthnswarea > estother)
		esthnswarea -= estother;

	shm_toc_estimate_chunk(&pcxt->estimator, esthnswarea);
	shm_toc_estimate_keys(&pcxt->estimator, 2);

	/* Finally, estimate PARALLEL_KEY_QUERY_TEXT space */
	if (debug_query_string)
	{
		querylen = strlen(debug_query_string);
		shm_toc_estimate_chunk(&pcxt->estimator, querylen + 1);
		shm_toc_estimate_keys(&pcxt->estimator, 1);
	}
	else
		querylen = 0;			/* keep compiler quiet */

	/* Everyone's had a chance to ask for space, so now create the DSM */
	InitializeParallelDSM(pcxt);

	/* If no DSM segment was available, back out (do serial build) */
	if (pcxt->seg == NULL)
	{
		if (IsMVCCSnapshot(snapshot))
			UnregisterSnapshot(snapshot);
		DestroyParallelContext(pcxt);
		ExitParallelMode();
		return;
	}

	/* Store shared build state, for which we reserved space */
	hnswshared = (HnswShared *) shm_toc_allocate(pcxt->toc, esthnswshared);
	/* Initialize immutable state */
	hnswshared->heaprelid = RelationGetRelid(buildstate->heap);
	hnswshared->indexrelid = RelationGetRelid(buildstate->index);
	hnswshared->isconcurrent = isconcurrent;
	hnswshared->multiBuild = multiBuild;
	hnswshared->buildCol = buildCol;
	hnswshared->progressBase = progressBase;
	ConditionVariableInit(&hnswshared->workersdonecv);
	SpinLockInit(&hnswshared->mutex);
	/* Initialize mutable state */
	hnswshared->nparticipantsdone = 0;
	hnswshared->reltuples = 0;
	table_parallelscan_initialize(buildstate->heap,
								  ParallelTableScanFromHnswShared(hnswshared),
								  snapshot);

	hnswarea = (char *) shm_toc_allocate(pcxt->toc, esthnswarea);
	/* Report less than allocated so never fails */
	InitGraph(&hnswshared->graphData, hnswarea, esthnswarea - 1024 * 1024);

	/*
	 * Avoid base address for relptr for Postgres < 14.5
	 * https://github.com/postgres/postgres/commit/7201cd18627afc64850537806da7f22150d1a83b
	 */
#if PG_VERSION_NUM < 140005
	hnswshared->graphData.memoryUsed += MAXALIGN(1);
#endif

	shm_toc_insert(pcxt->toc, PARALLEL_KEY_HNSW_SHARED, hnswshared);
	shm_toc_insert(pcxt->toc, PARALLEL_KEY_HNSW_AREA, hnswarea);

	/* Store query string for workers */
	if (debug_query_string)
	{
		char	   *sharedquery;

		sharedquery = (char *) shm_toc_allocate(pcxt->toc, querylen + 1);
		memcpy(sharedquery, debug_query_string, querylen + 1);
		shm_toc_insert(pcxt->toc, PARALLEL_KEY_QUERY_TEXT, sharedquery);
	}

	/* Launch workers, saving status for leader/caller */
	LaunchParallelWorkers(pcxt);
	hnswleader->pcxt = pcxt;
	hnswleader->nparticipanttuplesorts = pcxt->nworkers_launched;
	if (leaderparticipates)
		hnswleader->nparticipanttuplesorts++;
	hnswleader->hnswshared = hnswshared;
	hnswleader->snapshot = snapshot;
	hnswleader->hnswarea = hnswarea;

	/* If no workers were successfully launched, back out (do serial build) */
	if (pcxt->nworkers_launched == 0)
	{
		HnswEndParallel(hnswleader);
		return;
	}

	/* Log participants */
	ereport(DEBUG1, (errmsg("using %d parallel workers", pcxt->nworkers_launched)));

	/* Save leader state now that it's clear build will be parallel */
	buildstate->hnswleader = hnswleader;

	/* Join heap scan ourselves */
	if (leaderparticipates)
		HnswLeaderParticipateAsWorker(buildstate);

	/* Wait for all launched workers */
	WaitForParallelWorkersToAttach(pcxt);
}

static void
HnswBeginParallel(HnswBuildState * buildstate, bool isconcurrent, int request)
{
	HnswBeginParallelInternal(buildstate, isconcurrent, request, false, 0, 0);
}

static void
HnswBeginParallelColumn(HnswBuildState * buildstate, bool isconcurrent, int request,
						int buildCol, double progressBase)
{
	HnswBeginParallelInternal(buildstate, isconcurrent, request, true,
							  buildCol, progressBase);
}

/*
 * Begin parallel collaborative multi-column build with a unified DSM slab pool.
 */
static void
HnswBeginParallelMulti(HnswBuildStateMulti *mstate, bool isconcurrent, int request)
{
	ParallelContext *pcxt;
	Snapshot	snapshot;
	Size		budgetTotal;
	Size		auxMemory;
	Size		netBudget;
	Size		slabSize;
	int32		numSlabs;
	Size		estshared;
	Size		estarea;
	HnswSharedMulti *shared;
	int32	   *slabNext;
	char	   *hnswarea;
	HnswLeaderMulti *leader = (HnswLeaderMulti *) palloc0(sizeof(HnswLeaderMulti));
	bool		leaderparticipates = true;
	int			querylen = 0;
	int32		i;
	int			col;

#ifdef DISABLE_LEADER_PARTICIPATION
	leaderparticipates = false;
#endif

	budgetTotal = (Size) maintenance_work_mem * 1024L;
	auxMemory = ComputeAuxMemory(budgetTotal, request);
	netBudget = (budgetTotal > auxMemory) ? (budgetTotal - auxMemory) : 0;
	slabSize = ComputeSlabSize(netBudget);
	numSlabs = (int32) (netBudget / slabSize);
	if (numSlabs < 1)
	{
		slabSize = (Size) 64 * 1024;
		numSlabs = Max(1, (int32) (netBudget / slabSize));
	}
	estarea = (Size) numSlabs * slabSize;

	EnterParallelMode();
	Assert(request > 0);
	pcxt = CreateParallelContext("hybrid_vector", "HnswParallelBuildMain", request);

	if (!isconcurrent)
		snapshot = SnapshotAny;
	else
		snapshot = RegisterSnapshot(GetTransactionSnapshot());

	estshared = ParallelEstimateSharedMulti(mstate->heap, snapshot, numSlabs);
	shm_toc_estimate_chunk(&pcxt->estimator, estshared);
	shm_toc_estimate_chunk(&pcxt->estimator, estarea);
	shm_toc_estimate_keys(&pcxt->estimator, 2);

	if (debug_query_string)
	{
		querylen = strlen(debug_query_string);
		shm_toc_estimate_chunk(&pcxt->estimator, querylen + 1);
		shm_toc_estimate_keys(&pcxt->estimator, 1);
	}

	InitializeParallelDSM(pcxt);

	/* Back out cleanly to serial collaborative build if DSM unavailable */
	if (pcxt->seg == NULL)
	{
		if (IsMVCCSnapshot(snapshot))
			UnregisterSnapshot(snapshot);
		DestroyParallelContext(pcxt);
		ExitParallelMode();
		pfree(leader);
		return;
	}

	shared = (HnswSharedMulti *) shm_toc_allocate(pcxt->toc, estshared);
	MemSet(shared, 0, sizeof(HnswSharedMulti));

	shared->heaprelid = RelationGetRelid(mstate->heap);
	shared->indexrelid = RelationGetRelid(mstate->index);
	shared->isconcurrent = isconcurrent;
	shared->nkeys = mstate->nkeys;
	shared->buildMode = mstate->buildMode;
	shared->budgetMode = mstate->budgetMode;
	shared->budgetTotal = budgetTotal;
	shared->auxMemory = auxMemory;
	shared->slabSize = slabSize;
	shared->numSlabs = numSlabs;

	ConditionVariableInit(&shared->workersdonecv);
	SpinLockInit(&shared->mutex);
	shared->nparticipantsdone = 0;
	shared->reltuples = 0;

	HnswInitLockTranche();
	LWLockInitialize(&shared->budgetLock, hnsw_lock_tranche_id);
	shared->lowSlabCursor = 0;
	shared->highSlabCursor = numSlabs - 1;
	shared->freeSlabHead = -1;
	shared->freeSlabCount = numSlabs;
	shared->peakTotalMemory = auxMemory;
	pg_atomic_init_u64(&shared->rowsScanned, 0);

	slabNext = SlabNextFromHnswSharedMulti(shared);
	for (i = 0; i < numSlabs; i++)
		slabNext[i] = -1;

	table_parallelscan_initialize(mstate->heap,
								  ParallelTableScanFromHnswSharedMulti(shared),
								  snapshot);

	hnswarea = (char *) shm_toc_allocate(pcxt->toc, estarea);

	for (col = 0; col < mstate->nkeys; col++)
	{
		HnswGraph  *g = HnswSharedMultiGetGraph(shared, col);
		int32		colMaxSlabs;

		InitGraph(g, hnswarea, estarea);
		if (mstate->budgetMode == HYDEX_BUDGET_FIXED)
			colMaxSlabs = Max(1, numSlabs / mstate->nkeys);
		else
			colMaxSlabs = numSlabs;
		g->maxSlabs = colMaxSlabs;
	}

	shm_toc_insert(pcxt->toc, PARALLEL_KEY_HNSW_SHARED_MULTI, shared);
	shm_toc_insert(pcxt->toc, PARALLEL_KEY_HNSW_AREA, hnswarea);

	if (debug_query_string)
	{
		char	   *sharedquery;

		sharedquery = (char *) shm_toc_allocate(pcxt->toc, querylen + 1);
		memcpy(sharedquery, debug_query_string, querylen + 1);
		shm_toc_insert(pcxt->toc, PARALLEL_KEY_QUERY_TEXT, sharedquery);
	}

	LaunchParallelWorkers(pcxt);
	leader->pcxt = pcxt;
	leader->nparticipants = pcxt->nworkers_launched + (leaderparticipates ? 1 : 0);
	leader->hnswshared = shared;
	leader->snapshot = snapshot;
	leader->hnswarea = hnswarea;

	/* Back out cleanly to serial collaborative build if 0 workers launched */
	if (pcxt->nworkers_launched == 0)
	{
		HnswEndParallelMulti(leader);
		pfree(leader);
		return;
	}

	ereport(DEBUG1, (errmsg("hydex collaborative build using %d parallel workers (slabs=%d slab_bytes=%zu)",
							pcxt->nworkers_launched, numSlabs, slabSize)));

	mstate->hnswleader = leader;
	mstate->hnswshared = shared;
	mstate->hnswarea = hnswarea;
	mstate->auxMemory = auxMemory;
	mstate->slabSize = slabSize;
	mstate->workersLaunched = pcxt->nworkers_launched;

	for (col = 0; col < mstate->nkeys; col++)
	{
		HnswBuildState *bs = &mstate->cols[col];

		bs->graph = HnswSharedMultiGetGraph(shared, col);
		bs->hnswarea = hnswarea;
		bs->hnswsharedmulti = shared;
		InitAllocator(&bs->allocator, &HnswSharedSlabAlloc, bs);
	}

	if (leaderparticipates)
		HnswParallelMultiScanAndInsert(mstate->heap, mstate->index, shared, hnswarea, true);

	WaitForParallelWorkersToAttach(pcxt);
}

/*
 * Compute parallel workers
 */
static int
ComputeParallelWorkers(Relation heap, Relation index)
{
	int			parallel_workers;

	/* Make sure it's safe to use parallel workers */
	parallel_workers = plan_create_index_workers(RelationGetRelid(heap), RelationGetRelid(index));
	if (parallel_workers == 0)
		return 0;

	/* Use parallel_workers storage parameter on table if set */
	parallel_workers = RelationGetParallelWorkers(heap, -1);
	if (parallel_workers != -1)
		return Min(parallel_workers, max_parallel_maintenance_workers);

	return max_parallel_maintenance_workers;
}

/*
 * Build graph
 */
static void
BuildGraph(HnswBuildState * buildstate, ForkNumber forkNum)
{
	int			parallel_workers = 0;

	pgstat_progress_update_param(PROGRESS_CREATEIDX_SUBPHASE, PROGRESS_HNSW_PHASE_LOAD);

	/* Calculate parallel workers */
	if (buildstate->heap != NULL)
		parallel_workers = ComputeParallelWorkers(buildstate->heap, buildstate->index);

	/* Attempt to launch parallel worker scan when required */
	if (parallel_workers > 0)
		HnswBeginParallel(buildstate, buildstate->indexInfo->ii_Concurrent, parallel_workers);

	/* Add tuples to graph */
	if (buildstate->heap != NULL)
	{
		if (buildstate->hnswleader)
			buildstate->reltuples = ParallelHeapScan(buildstate);
		else
			buildstate->reltuples = table_index_build_scan(buildstate->heap, buildstate->index, buildstate->indexInfo,
														   true, true, BuildCallback, (void *) buildstate, NULL);

		buildstate->indtuples = buildstate->graph->indtuples;
	}

	/* Flush pages */
	if (!buildstate->graph->flushed)
		FlushPages(buildstate);

	/* End parallel build */
	if (buildstate->hnswleader)
		HnswEndParallel(buildstate->hnswleader);
}

static void
LogHydexBuildStats(HnswBuildStateMulti *mstate)
{
	HnswGraph  *g0 = &mstate->cols[0].graphData;
	HnswGraph  *g1 = (mstate->nkeys > 1) ? &mstate->cols[1].graphData : g0;

	ereport(DEBUG1,
			(errmsg("hydex build stats: mode=%s budget_mode=%s parallel=%d workers=%d heap_scans=%d rows=" INT64_FORMAT
					" budget_bytes=%zu aux_bytes=%zu slab_bytes=%zu peak_total_bytes=%zu"
					" col0=(tuples=" INT64_FORMAT " peak_bytes=%zu flush_row=" INT64_FORMAT " flush_tuples=" INT64_FORMAT " disk_inserts=" INT64_FORMAT ")"
					" col1=(tuples=" INT64_FORMAT " peak_bytes=%zu flush_row=" INT64_FORMAT " flush_tuples=" INT64_FORMAT " disk_inserts=" INT64_FORMAT ")",
					HydexBuildModeName(mstate->buildMode),
					HydexBudgetModeName(mstate->budgetMode),
					mstate->workersLaunched > 0 ? 1 : 0,
					mstate->workersLaunched,
					mstate->heapScans,
					mstate->rowsScanned,
					mstate->budgetTotal,
					mstate->auxMemory,
					mstate->slabSize,
					mstate->peakTotalMemory,
					(int64) g0->indtuples, g0->peakMemory, g0->flushAtRow, g0->flushAtTuples, g0->diskInserts,
					(int64) g1->indtuples, g1->peakMemory, g1->flushAtRow, g1->flushAtTuples, g1->diskInserts)));
}

static void
BuildGraphMultiColumn(HnswBuildStateMulti *buildstatemulti, ForkNumber forkNum)
{
	double		progressBase = 0;
	int			col;

	for (col = 0; col < buildstatemulti->nkeys; col++)
	{
		HnswBuildState *buildstate = &buildstatemulti->cols[col];
		int			parallel_workers = 0;

		if (buildstatemulti->heap != NULL)
			parallel_workers = ComputeParallelWorkers(buildstatemulti->heap,
													  buildstatemulti->index);

		if (parallel_workers > 0)
			HnswBeginParallelColumn(buildstate, buildstate->indexInfo->ii_Concurrent,
									parallel_workers, col, progressBase);

		if (buildstatemulti->heap != NULL)
		{
			double		reltuples;

			buildstatemulti->heapScans++;

			if (buildstate->hnswleader)
			{
				if (buildstate->hnswleader->pcxt->nworkers_launched > buildstatemulti->workersLaunched)
					buildstatemulti->workersLaunched = buildstate->hnswleader->pcxt->nworkers_launched;
				reltuples = ParallelHeapScan(buildstate);
			}
			else
			{
				HnswBuildColumnState columnstate;

				columnstate.buildstate = buildstate;
				columnstate.col = col;
				columnstate.progressBase = progressBase;
				columnstate.rowsScanned = 0;

				reltuples = table_index_build_scan(buildstatemulti->heap,
												   buildstatemulti->index,
												   buildstatemulti->indexInfo,
												   true, true,
												   BuildCallbackColumn,
												   (void *) &columnstate,
												   NULL);
			}

			buildstate->reltuples = (col == 0) ? reltuples : 0;
			if (col == 0)
				buildstatemulti->rowsScanned = (int64) reltuples;
		}

		buildstate->indtuples = buildstate->graph->indtuples;

		if (!buildstate->graph->flushed)
			FlushPagesColumn(buildstate, col);

		buildstate->indtuples = buildstate->graph->indtuples;

		/* Preserve graph metrics locally before DSM teardown */
		if (buildstate->graph != &buildstate->graphData)
		{
			buildstate->graphData = *buildstate->graph;
			buildstate->graph = &buildstate->graphData;
		}

		if (buildstatemulti->auxMemory + buildstate->graphData.peakMemory > buildstatemulti->peakTotalMemory)
			buildstatemulti->peakTotalMemory = buildstatemulti->auxMemory + buildstate->graphData.peakMemory;

		if (buildstate->hnswleader)
		{
			HnswEndParallel(buildstate->hnswleader);
			buildstate->hnswleader = NULL;
		}

		progressBase += buildstate->indtuples;
	}

	(void) forkNum;
}

static void
BuildGraphMultiCollaborative(HnswBuildStateMulti *mstate, ForkNumber forkNum)
{
	int			parallel_workers = 0;
	double		reltuples = 0;
	int			col;

	if (mstate->heap != NULL)
		parallel_workers = ComputeParallelWorkers(mstate->heap, mstate->index);

	if (parallel_workers > 0)
		HnswBeginParallelMulti(mstate, mstate->indexInfo->ii_Concurrent, parallel_workers);

	if (mstate->heap != NULL)
	{
		mstate->heapScans = 1;

		if (mstate->hnswleader != NULL)
		{
			reltuples = ParallelHeapScanMulti(mstate);
		}
		else
		{
			reltuples = table_index_build_scan(mstate->heap, mstate->index,
											   mstate->indexInfo, true, true,
											   BuildCallbackMulti,
											   (void *) mstate, NULL);
			FlushCollaborativeBatch(mstate);
		}

		mstate->cols[0].reltuples = reltuples;
	}

	/* Flush any graphs still remaining in memory at end of scan */
	for (col = 0; col < mstate->nkeys; col++)
	{
		if (!mstate->cols[col].graph->flushed)
			FlushColumnLocked(mstate, col, false);
	}

	/* Snapshot shared metrics into local state before DSM teardown */
	if (mstate->hnswshared != NULL)
	{
		mstate->rowsScanned = (int64) pg_atomic_read_u64(&mstate->hnswshared->rowsScanned);
		mstate->peakTotalMemory = mstate->hnswshared->peakTotalMemory;
	}

	for (col = 0; col < mstate->nkeys; col++)
	{
		HnswBuildState *bs = &mstate->cols[col];

		if (bs->graph != &bs->graphData)
		{
			bs->graphData = *bs->graph;
			bs->graph = &bs->graphData;
		}
		bs->indtuples = bs->graphData.indtuples;
		bs->hnswarea = NULL;
		bs->hnswsharedmulti = NULL;
	}

	if (mstate->hnswleader != NULL)
	{
		HnswEndParallelMulti(mstate->hnswleader);
		pfree(mstate->hnswleader);
		mstate->hnswleader = NULL;
		mstate->hnswshared = NULL;
		mstate->hnswarea = NULL;
	}

	(void) forkNum;
}

static void
BuildGraphMulti(HnswBuildStateMulti * buildstatemulti, ForkNumber forkNum)
{
	pgstat_progress_update_param(PROGRESS_CREATEIDX_SUBPHASE,
								 PROGRESS_HNSW_PHASE_LOAD);

	CreateMetaPageMulti(buildstatemulti);

	if (buildstatemulti->buildMode == HYDEX_BUILD_COLUMN || buildstatemulti->nkeys <= 1)
		BuildGraphMultiColumn(buildstatemulti, forkNum);
	else
		BuildGraphMultiCollaborative(buildstatemulti, forkNum);

	LogHydexBuildStats(buildstatemulti);
}
/*
 * Build the index
 */
static void
BuildIndex(Relation heap, Relation index, IndexInfo *indexInfo,
		   HnswBuildState * buildstate, ForkNumber forkNum)
{
#ifdef HNSW_MEMORY
	SeedRandom(42);
#endif

	InitBuildState(buildstate, heap, index, indexInfo, forkNum);

	BuildGraph(buildstate, forkNum);

	if (RelationNeedsWAL(index) || forkNum == INIT_FORKNUM)
		log_newpage_range(index, forkNum, 0, RelationGetNumberOfBlocksInFork(index, forkNum), true);

	FreeBuildState(buildstate);
}

static void
BuildIndexMulti(Relation heap, Relation index, IndexInfo *indexInfo,
		   HnswBuildStateMulti * buildstatemulti, ForkNumber forkNum)
{
#ifdef HNSW_MEMORY
	SeedRandom(42);
#endif

	InitBuildStateMulti(buildstatemulti, heap, index, indexInfo, forkNum);

	BuildGraphMulti(buildstatemulti, forkNum);

	if (RelationNeedsWAL(index) || forkNum == INIT_FORKNUM)
		log_newpage_range(index, forkNum, 0, RelationGetNumberOfBlocksInFork(index, forkNum), true);

	for (int i = 0; i < buildstatemulti->nkeys; i++)
		FreeBuildState(&buildstatemulti->cols[i]);
	if (buildstatemulti->batchRows != NULL)
	{
		pfree(buildstatemulti->batchRows);
		buildstatemulti->batchRows = NULL;
	}
	if (buildstatemulti->batchCtx != NULL)
	{
		MemoryContextDelete(buildstatemulti->batchCtx);
		buildstatemulti->batchCtx = NULL;
	}
	if (buildstatemulti->callbackTmpCtx != NULL)
	{
		MemoryContextDelete(buildstatemulti->callbackTmpCtx);
		buildstatemulti->callbackTmpCtx = NULL;
	}
}
/*
 * Build the index for a logged table
 */
IndexBuildResult *
hnswbuild(Relation heap, Relation index, IndexInfo *indexInfo)
{
	IndexBuildResult *result;
	HnswBuildState buildstate;

	BuildIndex(heap, index, indexInfo, &buildstate, MAIN_FORKNUM);

	result = (IndexBuildResult *) palloc(sizeof(IndexBuildResult));
	result->heap_tuples = buildstate.reltuples;
	result->index_tuples = buildstate.indtuples;

	return result;
}

/* Relation heap
 * 被索引的 表
 * 对应 test1
 * 你从它扫描每一行，取 emb1 / emb2
 */

/* Relation index
 * 正在构建的 索引 relation
 * 对应 idx_chinese_emb_hnsw_ip
 * 包含: index tuple layout
 *		opclass
 *		indcollation
 *		rd_options（WITH 里的参数）
 */
IndexBuildResult *
hnswbuildmulti(Relation heap, Relation index, IndexInfo *indexInfo)
{
	IndexBuildResult *result;
	HnswBuildStateMulti buildstatemulti;

	BuildIndexMulti(heap, index, indexInfo, &buildstatemulti, MAIN_FORKNUM);


	result = (IndexBuildResult *) palloc(sizeof(IndexBuildResult));	// 构建完成后，填充返回结果
	result->heap_tuples = buildstatemulti.cols[0].reltuples;
	/* 实际插入了多少索引条目：两张图分别插入，求和 */
	result->index_tuples = 0;
	for (int col = 0; col < buildstatemulti.nkeys; col++)
		result->index_tuples += buildstatemulti.cols[col].indtuples;

	return result;
}

IndexBuildResult *
hnswbuild_dispatch(Relation heap, Relation index, IndexInfo *indexInfo)
{
	int nkeys;

	/* 以 key attrs 为准（不把 INCLUDE 算进去） */
	nkeys = indexInfo->ii_NumIndexKeyAttrs;

	if (nkeys <= 1)
		return hnswbuild(heap, index, indexInfo);
	else
		return hnswbuildmulti(heap, index, indexInfo);
}

/*
 * Build the index for an unlogged table
 */
// todo dkx
void
hnswbuildempty(Relation index)
{
	IndexInfo  *indexInfo = BuildIndexInfo(index);
	HnswBuildState buildstate;

	BuildIndex(NULL, index, indexInfo, &buildstate, INIT_FORKNUM);
}

/*
 * Build the index for an unlogged table (multi-column)
 */
void
hnswbuildemptymulti(Relation index)
{
	IndexInfo *indexInfo = BuildIndexInfo(index);
	HnswBuildStateMulti buildstatemulti;

	MemSet(&buildstatemulti, 0, sizeof(buildstatemulti));

	/* heap == NULL, INIT_FORKNUM: initialize empty index structure */
	BuildIndexMulti(NULL, index, indexInfo, &buildstatemulti, INIT_FORKNUM);

	/* 注意：BuildIndexMulti 里需要负责释放 buildstatemulti->cols 数组本身 */
}


void
hnswbuildempty_dispatch(Relation index)
{
	IndexInfo *indexInfo = BuildIndexInfo(index);
	int nkeys = indexInfo->ii_NumIndexKeyAttrs;

	if (nkeys <= 1)
		hnswbuildempty(index);       /* 原版函数：保持不改名 */
	else
		hnswbuildemptymulti(index);  /* 新增 multi */
}
