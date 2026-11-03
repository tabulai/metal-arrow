#include "ma_arrow.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Arrow C test line %d: %s\n",__LINE__,#x); abort(); } } while(0)
static int arrays_released=0, schemas_released=0;
static void release_array(struct ArrowArray* array) { ++arrays_released; array->release=NULL; }
static void release_schema(struct ArrowSchema* schema) { ++schemas_released; schema->release=NULL; }
int main(void) {
    ma_context_options settings={0};
    settings.struct_size=sizeof(settings);settings.abi_version=MA_RUNTIME_ABI_VERSION;
    settings.storage_kind=MA_BUFFER_CPU;settings.memory_limit_bytes=4096;
    ma_context* context=NULL;
    CHECK(ma_context_create(&settings,&context)==MA_OK);
    const int64_t values[]={13,17,23};
    const void* buffers[]={NULL,values};
    struct ArrowArray array={0};
    array.length=2;array.offset=1;array.n_buffers=2;array.buffers=buffers;array.release=release_array;
    struct ArrowSchema schema={0};
    schema.format="l";schema.name="vertices";schema.flags=ARROW_FLAG_NULLABLE;schema.release=release_schema;
    ma_column* column=NULL;
    CHECK(ma_column_import(context,&array,&schema,NULL,&column)==MA_OK);
    CHECK(array.release==NULL && schema.release==NULL && arrays_released==1 && schemas_released==1);
    ma_column_info info={0};info.struct_size=sizeof(info);info.abi_version=MA_ARROW_ABI_VERSION;
    CHECK(ma_column_get_info(column,&info)==MA_OK && info.length==2 && info.offset==0 && info.copied_bytes==16);
    const int64_t positions[]={1,0};
    const void* index_buffers[]={NULL,positions};
    struct ArrowArray index_array={0};
    index_array.length=2;index_array.n_buffers=2;index_array.buffers=index_buffers;index_array.release=release_array;
    struct ArrowSchema index_schema={0};
    index_schema.format="l";index_schema.flags=ARROW_FLAG_NULLABLE;index_schema.release=release_schema;
    ma_column* indices=NULL;
    CHECK(ma_column_import(context,&index_array,&index_schema,NULL,&indices)==MA_OK);
    ma_column* taken=NULL;
    CHECK(ma_column_take(context,column,indices,MA_EXECUTION_AUTO,&taken)==MA_OK);
    ma_column_info taken_info={0};taken_info.struct_size=sizeof(taken_info);taken_info.abi_version=MA_ARROW_ABI_VERSION;
    CHECK(ma_column_get_info(taken,&taken_info)==MA_OK && taken_info.length==2 && taken_info.copied_bytes==16);
    ma_column* unchanged=taken;
    CHECK(ma_column_filter(context,column,indices,2u,MA_EXECUTION_CPU,&unchanged)==MA_EINVAL && unchanged==taken);
    ma_column_release(taken);ma_column_release(indices);
    struct ArrowArray exported={0};struct ArrowSchema exported_schema={0};
    CHECK(ma_column_export(column,&exported,&exported_schema)==MA_OK);
    ma_column_release(column);ma_context_release(context);
    CHECK(exported.length==2 && !memcmp(exported.buffers[1],values+1,16));
    CHECK(!strcmp(exported_schema.name,"vertices"));
    struct ArrowArray moved=exported;exported.release=NULL;
    moved.release(&moved);exported_schema.release(&exported_schema);
    CHECK(!moved.release && !exported_schema.release);
    puts("Arrow C header, import/export and relocated ownership passed");
    return 0;
}
