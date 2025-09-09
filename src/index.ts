import dotenv from 'dotenv';
// import  * as ollama  from 'ollama';
import { ChromaClient, EmbeddingFunction } from "chromadb";
import { OllamaEmbeddings } from '@langchain/ollama';
import { Ollama } from "@langchain/ollama";
import readline from "readline";
import { CheerioWebBaseLoader } from "@langchain/community/document_loaders/web/cheerio";
import { PlaywrightWebBaseLoader } from "@langchain/community/document_loaders/web/playwright";
// import { Chroma } from "@langchain/community/vectorstores/chroma"; 

import { RecursiveCharacterTextSplitter} from '@langchain/textsplitters';
import { Document } from '@langchain/core/documents';
// import { ChatPromptTemplate } from "@langchain/core/prompts";
 

dotenv.config();
const rl = readline.createInterface({
  input: process.stdin,
  output: process.stdout,
});
async function askQuestion(prompt: string) {
  return new Promise<string>((resolve) => {
    rl.question(prompt, resolve);
  });
}

async function main() {
  const loader = new PlaywrightWebBaseLoader("https://en.wikipedia.org/wiki/Car",{
      launchOptions: { headless: true },
      // Tell loader how to extract text (instead of raw HTML)
      async evaluate(page, browser) {
        const text = await page.evaluate(() => {
          // Extract visible text only
          return document.body.innerText;
        });
        return text;
      },
    });
  // const loader = new CheerioWebBaseLoader("https://en.wikipedia.org/wiki/Car");

const docs = await loader.load();
const rawText = docs[0].pageContent.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim();
  // chunk create
  const splitter = new RecursiveCharacterTextSplitter({chunkSize:500,chunkOverlap:50});
  // create the document 
  const doc = await splitter.splitDocuments(docs.map((d) => new Document({ pageContent: d.pageContent })));
    const collection = await init();
 const ids =  doc.map((_,index)=> `doc_chunk_${index}`);
  const documents = doc.map(chunk => chunk.pageContent);

// if (ids.length !== documents.length) {
//     throw new Error('IDs and documents length mismatch!');
//   }
  console.log(ids)
 



// const queryText = "What are the types of cars?";
  //  const results = await collection.query({
  //   queryTexts: [queryText],
  //   nResults: 3 // top 3 matches
  // });

  //    const rl = readline.createInterface({
  //   input: process.stdin,
  //   output: process.stdout,
  // });
  const embeddingclass = new OllamaEmbeddingFunction();
  const embeddings = await embeddingclass.generate(documents);
   await collection.add({ids,documents:documents,embeddings})
   console.log("🚗 Ask me anything about Cars (type 'exit' to quit):");
 
   while(true) {
   const input = await askQuestion("> ");
    if (input.toLowerCase() === "exit") {
      rl.close();
      break;
    }
     await answerQuestion(input);
   }
  //  rl.question
  //  rl.on("line", async (input) => {
  //   if (input.toLowerCase() === "exit") {
  //     rl.close();
  //     process.exit(0);
  //   }

  //   await answerQuestion(input);
  //   console.log("Ask another question or type 'exit' to quit:");
  // });
}



async function answerQuestion(question: string) {
  const collection = await init();
  const results = await collection.query({
    queryTexts: [question],
    nResults: 3,
  });

 console.log("\n🔎 Query:", question);
 const context =  results.documents[0].map((doc, i) => {
    // console.log(`\n[${i + 1}]`, doc.slice(0, 200), "...");
      return  `${i+1}.${doc}`    
  });
    const prompt = `
You are a helpful assistant. Use the context below to answer the question.

Context:
${context}

Question: ${question}

Answer in a clear and concise way:
`;
 const llm = await new Ollama({ model: "llama3",
  baseUrl:'http://127.0.0.1:11500' });
  const answer = await llm.invoke(prompt);

  console.log(`\n💡 Answer: ${answer}\n`);
}


// client.getOrCreateCollection({ })
// const model = new ChatGoogleGenerativeAI({
//   apiKey: process.env.OPENAI_API_KEY, // Ensure your API key is in a .env file
//   model: "gemini-pro",
//   temperature: 0.7, // Optional: control randomness
// });
// const model =  Ollama.chat({
//   model: "llama3",
// });

 class OllamaEmbeddingFunction implements EmbeddingFunction {
   embedder: OllamaEmbeddings = new OllamaEmbeddings({
      model: "nomic-embed-text", // ✅ use embedding model, not llama3
      // baseUrl: "http://host.docker.internal:11434", // ensure Ollama is running
      baseUrl: "http://127.0.0.1:11500",
      // requestOptions: { : 30000 }
    });
  // constructor() {
  // this.embedder = new OllamaEmbeddings({
  //     model: "nomic-embed-text", // ✅ use embedding model, not llama3
  //     // baseUrl: "http://host.docker.internal:11434", // ensure Ollama is running
  //     baseUrl: "http://localhost:11434",
  //     // requestOptions: { : 30000 }
  //   });
  // }
  async generate(texts: string[]): Promise<number[][]> {
    // One call for all texts
   const embeddings = await  this.embedder.embedDocuments(texts);
  //  console.log("Generated embeddings:", embeddings.length, embeddings[0]?.length)
  console.log(embeddings,'embedding')
   return embeddings;
  }
  // async generate(texts: string[]): Promise<number[][]> { 
  //   // One call for all texts 
  //   const responses = await Promise.all( texts.map(async (text) => 
  //     { const response = await new OllamaEmbeddings({ model: "llama3", prompt: text, options:{ embedding_only:true, } });
  //   return response.embedding; 
  // }) ); 
  //   return responses; }
}

const init = async() =>{
    const client = new ChromaClient({
  host:'localhost',
  port:8000,
});
  const embeddingclass = new OllamaEmbeddingFunction();


const collection = await  client.getOrCreateCollection({name:'my_collection',embeddingFunction:embeddingclass}) 
return collection;
}
//add message to collection
// const addmess = async(id:string,text:string)=> {
//   try{
//   const collection = await init();
//   await collection.add({
//     ids:[id],
//     documents:[text]
//   })
//   console.log('addedtex with',id);
// }catch(err){
//   console.log(err)
// }
// }

// const getSimilarMessgae = async(text:string,limit:number=10)=>{
//  const collection = await init();
//  const result = collection.query({
//   queryTexts:[text],
//   nResults:limit
//  })
//  console.log("getSimilar messgae",(await result).documents[0]);
// }

// const main = async() =>{
//   await addmess('1','hello how are you ');
//   await addmess('2','sure i can book your appointment  ');
//   await addmess('3','wetaher is sunny and warm ');
//   await getSimilarMessgae('can you help me with booking',);
// };

main();
