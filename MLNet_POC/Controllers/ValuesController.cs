using Microsoft.Ajax.Utilities;
using MLNet_POC.Http;
using MLNet_POC.LLM;
using MLNet_POC.ML2;
using MLNet_POC.MLVector;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Threading.Tasks;
using System.Web.Http;

namespace MLNet_POC.Controllers
{
    public class ValuesController : ApiController
    {
        private readonly KeywordMatchClient _client = new KeywordMatchClient();
        private readonly OpenAIService _openAIService =  new OpenAIService("openAPIKEY");
        // GET api/values
        public IEnumerable<string> Get()
        {
            return new string[] { "value1", "value2" };
        }

        // GET api/values/5
        public string Get(int id)
        {
            return "value";
        }

        // POST api/values
        public void Post([FromBody] string value)
        {
        }

        // PUT api/values/5
        public void Put(int id, [FromBody] string value)
        {
        }

        // DELETE api/values/5
        public void Delete(int id)
        {
        }

        [HttpPost]
        [Route("api/match")]
        public IHttpActionResult MatchKeyword([FromBody] MatchRequest req)
        {
            /*            string modelPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "App_Data", "modelsent.onnx");
                        string voabPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "App_Data", "vocabsent.txt");
                        var s = new SentenceEmbedder(modelPath, voabPath);

                        var matcher = new KeywordMatcher(s);
                        var matches = matcher.Match(req.List1, req.List2);

                        return Ok(matches);*/

            // new implementation
            var result = _client.MatchListsAsync(req.List1, req.List2);
            return Ok(result);
        }

        public class MatchRequest
        {
            public string[] List1 { get; set; }
            public string[] List2 { get; set; }
        }


        //LLm_Final
        [HttpPost]
        [Route("api/compare")]
        public async Task<IHttpActionResult> Compare(MatchTextInput req)
        {
            try
            {
                if (req.MainList == null || req.ReferenceList == null)
                {
                    return Content(HttpStatusCode.BadRequest, new { detail = "Either main_list or reference_list is missing in the request" });
                }

                var result = await _openAIService.RunAsync(req.MainList, req.ReferenceList);
                return Ok(result);
            }
            catch (Exception ex)
            {
                return Content(HttpStatusCode.InternalServerError, new { detail = "Internal Server Error", error = ex.Message });
            }
        }
    }
}
